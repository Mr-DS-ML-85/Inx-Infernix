//! Minimal pure-Rust Jinja2 engine, scoped to HuggingFace chat templates.
//!
//! Every HF model ships a chat template (Jinja2) under the GGUF metadata key
//! `tokenizer.chat_template` (or in `tokenizer_config.json`). Supporting the
//! subset of Jinja2 those templates use is what lets us render ANY model's
//! prompt format without the Python/transformers stack.
//!
//! Implemented subset (covers the overwhelming majority of real templates):
//!   - `{{ expr }}` output, `{# comment #}`
//!   - `{% if %}/{% elif %}/{% else %}/{% endif %}`
//!   - `{% for x in seq %}` (+ `loop.index0/index/first/last/length/revindex`),
//!     tuple unpacking `{% for k, v in d.items() %}`, optional `if` filter,
//!     `{% else %}` empty-iter branch
//!   - `{% set x = expr %}`, `{% set x %}...{% endset %}`, `{% set ns.attr = x %}`
//!   - `{% macro f(a,b) %}...{% endmacro %}` and calls `{{ f(1,2) }}`
//!   - `{% do expr %}`, `{% generation %}`/`{% endgeneration %}` (transparent)
//!   - operators: `+ - * / // % ~`, comparisons, `and/or/not`, `in/not in`,
//!     `is`/`is not <test>`, inline `a if c else b`
//!   - filters: trim/default/length/upper/lower/capitalize/title/replace/join/
//!     tojson/string/int/list/first/last/reverse/selectattr(basic)
//!   - tests: defined/undefined/none/string/number/boolean/mapping/sequence/
//!     iterable/true/false/equalto/eq/in
//!   - str/list methods: strip/lstrip/rstrip/startswith/endswith/split/
//!     replace/upper/lower/title/capitalize/append/items/keys/values/get
//!   - builtins: range/namespace/dict/raise_exception
//!   - whitespace control: `trim_blocks` + `lstrip_blocks` (transformers
//!     defaults) plus explicit `{%- -%}` / `{{- -}}` / `{%+` markers
//!
//! Unknown constructs degrade gracefully (skipped, never panic) so we always
//! produce *some* prompt rather than failing a generation request.

use std::collections::BTreeMap;

/// Map type of `Value::Map` (ordered by insertion).
pub type JMap = indexmap::IndexMap<String, Value>;

// ───────────────────────────── Value ─────────────────────────────

/// A Jinja runtime value. `Undefined` is distinct from `None` (null) so that
/// `is defined` / `is none` tests behave like Python/Jinja.
#[derive(Debug, Clone)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    /// Insertion-ordered like a Python dict: `tojson` and `items()` must see
    /// the keys in the order the request sent them, as HF/minja do.
    Map(JMap),
}

impl Value {
    pub fn str<S: Into<String>>(s: S) -> Value { Value::Str(s.into()) }

    /// Python/Jinja truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Map(m) => !m.is_empty(),
        }
    }

    /// Render to string for `{{ }}` output and `~`/`+` string concatenation.
    pub fn render(&self) -> String {
        match self {
            Value::Undefined => String::new(),
            Value::None => "None".to_string(),
            Value::Bool(b) => if *b { "True".into() } else { "False".into() },
            Value::Int(i) => i.to_string(),
            Value::Float(f) => {
                if f.fract() == 0.0 && f.is_finite() { format!("{:.1}", f) } else { format!("{}", f) }
            }
            Value::Str(s) => s.clone(),
            Value::List(l) => {
                let parts: Vec<String> = l.iter().map(|v| v.repr()).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Map(m) => {
                let parts: Vec<String> = m.iter().map(|(k, v)| format!("'{}': {}", k, v.repr())).collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    /// Python repr (quotes strings) — used inside list/dict rendering.
    fn repr(&self) -> String {
        match self {
            Value::Str(s) => format!("'{}'", s),
            other => other.render(),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Attribute / item access (`x.attr`, `x['k']`, `x[i]`).
    fn get(&self, key: &Value) -> Value {
        match self {
            Value::Map(m) => {
                let k = key.render();
                m.get(&k).cloned().unwrap_or(Value::Undefined)
            }
            Value::List(l) => {
                if let Some(i) = key.as_f64() {
                    let mut idx = i as i64;
                    if idx < 0 { idx += l.len() as i64; }
                    if idx >= 0 && (idx as usize) < l.len() { return l[idx as usize].clone(); }
                }
                Value::Undefined
            }
            Value::Str(s) => {
                if let Some(i) = key.as_f64() {
                    let chars: Vec<char> = s.chars().collect();
                    let mut idx = i as i64;
                    if idx < 0 { idx += chars.len() as i64; }
                    if idx >= 0 && (idx as usize) < chars.len() {
                        return Value::Str(chars[idx as usize].to_string());
                    }
                }
                Value::Undefined
            }
            _ => Value::Undefined,
        }
    }

    fn loose_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Undefined, Value::Undefined) => true,
            (Value::None, Value::None) => true,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            _ => match (self.as_f64(), other.as_f64()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
        }
    }
}

/// Convert serde_json into a Jinja `Value` (used to pass message dicts).
pub fn from_json(j: &serde_json::Value) -> Value {
    match j {
        serde_json::Value::Null => Value::None,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() { Value::Int(i) }
            else { Value::Float(n.as_f64().unwrap_or(0.0)) }
        }
        serde_json::Value::String(s) => Value::Str(s.clone()),
        serde_json::Value::Array(a) => Value::List(a.iter().map(from_json).collect()),
        serde_json::Value::Object(o) => {
            let mut m = JMap::new();
            for (k, v) in o { m.insert(k.clone(), from_json(v)); }
            Value::Map(m)
        }
    }
}

fn to_json(v: &Value) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        Value::Undefined | Value::None => J::Null,
        Value::Bool(b) => J::Bool(*b),
        Value::Int(i) => J::Number((*i).into()),
        Value::Float(f) => serde_json::Number::from_f64(*f).map(J::Number).unwrap_or(J::Null),
        Value::Str(s) => J::String(s.clone()),
        Value::List(l) => J::Array(l.iter().map(to_json).collect()),
        Value::Map(m) => {
            let mut o = serde_json::Map::new();
            for (k, v) in m { o.insert(k.clone(), to_json(v)); }
            J::Object(o)
        }
    }
}

/// Python `json.dumps(v, ensure_ascii=False)` as HF transformers' `tojson`
/// filter (and llama.cpp's minja) produce it: keys in insertion order, `", "`
/// and `": "` separators, or newline + `indent` spaces when indenting. Chat
/// templates render tool schemas and tool-call arguments through it, so the
/// model sees the exact byte layout it was trained on.
fn py_dumps(v: &Value, indent: Option<usize>, depth: usize, out: &mut String) {
    let nl = |out: &mut String, d: usize| if let Some(n) = indent { out.push('\n'); out.push_str(&" ".repeat(n * d)); };
    match v {
        Value::Map(m) => {
            if m.is_empty() { out.push_str("{}"); return; }
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 { out.push_str(if indent.is_some() { "," } else { ", " }); }
                nl(out, depth + 1);
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_dumps(x, indent, depth + 1, out);
            }
            nl(out, depth);
            out.push('}');
        }
        Value::List(l) => {
            if l.is_empty() { out.push_str("[]"); return; }
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 { out.push_str(if indent.is_some() { "," } else { ", " }); }
                nl(out, depth + 1);
                py_dumps(x, indent, depth + 1, out);
            }
            nl(out, depth);
            out.push(']');
        }
        Value::Float(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 => {
            out.push_str(&format!("{f:.1}"));
        }
        other => out.push_str(&serde_json::to_string(&to_json(other)).unwrap_or_default()),
    }
}

/// Python `seq[start:stop:step]`: negative indices count from the end,
/// out-of-range bounds clamp, omitted bounds default by the sign of `step`.
/// `step == 0` (a ValueError in Python) yields an empty sequence.
fn py_slice<T: Clone>(v: &[T], start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<T> {
    let n = v.len() as i64;
    if step == 0 { return Vec::new(); }
    let norm = |i: i64, lo: i64, hi: i64| -> i64 {
        let i = if i < 0 { i + n } else { i };
        i.clamp(lo, hi)
    };
    let mut out = Vec::new();
    if step > 0 {
        let a = start.map_or(0, |i| norm(i, 0, n));
        let z = stop.map_or(n, |i| norm(i, 0, n));
        let mut i = a;
        while i < z { out.push(v[i as usize].clone()); i += step; }
    } else {
        let a = start.map_or(n - 1, |i| norm(i, -1, n - 1));
        let z = stop.map_or(-1, |i| norm(i, -1, n - 1));
        let mut i = a;
        while i > z { out.push(v[i as usize].clone()); i += step; }
    }
    out
}

// ───────────────────────────── AST ─────────────────────────────

#[derive(Debug, Clone)]
enum Arg { Pos(Expr), Kw(String, Expr) }

#[derive(Debug, Clone)]
enum Expr {
    Const(Value),
    Var(String),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    /// `x[start:stop:step]`, Python semantics; `None` = omitted bound.
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(String, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(String, Expr)>),
    Test(Box<Expr>, bool, String, Vec<Arg>),
    Filter(Box<Expr>, String, Vec<Arg>),
    Call(Box<Expr>, Vec<Arg>),
    Method(Box<Expr>, String, Vec<Arg>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>), // then, cond, else
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Output(Expr),
    If(Vec<(Expr, Vec<Node>)>, Option<Vec<Node>>),
    For {
        targets: Vec<String>,
        iter: Expr,
        cond: Option<Expr>,
        body: Vec<Node>,
        else_body: Option<Vec<Node>>,
    },
    Set { target: Expr, value: Expr },
    SetBlock { target: Expr, body: Vec<Node> },
    Macro { name: String, params: Vec<(String, Option<Expr>)>, body: Vec<Node> },
    Do(Expr),
}

#[derive(Debug, Clone)]
struct Macro { params: Vec<(String, Option<Expr>)>, body: Vec<Node> }

// ─────────────────────── Template lexer (raw blocks) ───────────────────────

#[derive(Debug)]
enum Raw {
    Text(String),
    Var { src: String, lstrip: bool, rstrip: bool },
    Block { src: String, lstrip: bool, rstrip: bool },
    Comment { lstrip: bool, rstrip: bool },
}

/// Split template into raw blocks, recording explicit `-`/`+` trim markers.
fn lex_raw(src: &str) -> Vec<Raw> {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut text_start = 0usize;
    while i < n {
        if i + 1 < n && b[i] == b'{' && (b[i + 1] == b'{' || b[i + 1] == b'%' || b[i + 1] == b'#') {
            if i > text_start {
                out.push(Raw::Text(src[text_start..i].to_string()));
            }
            let kind = b[i + 1];
            let mut j = i + 2;
            // explicit left markers
            let mut lstrip = false;
            if j < n && (b[j] == b'-' || b[j] == b'+') { lstrip = b[j] == b'-'; j += 1; }
            let (close_a, close_b) = match kind { b'{' => (b'}', b'}'), b'%' => (b'%', b'}'), _ => (b'#', b'}') };
            // find closing delimiter
            let mut k = j;
            let mut end = None;
            while k + 1 < n {
                if b[k] == close_a && b[k + 1] == close_b { end = Some(k); break; }
                // allow a trailing '-'/'+' just before close
                k += 1;
            }
            let close_at = match end { Some(e) => e, None => { // unterminated: treat rest as text
                out.push(Raw::Text(src[i..].to_string())); text_start = n; break; } };
            // explicit right marker is the char immediately before close_at
            let mut content_end = close_at;
            let mut rstrip = false;
            if content_end > j {
                let c = b[content_end - 1];
                if c == b'-' || c == b'+' { rstrip = c == b'-'; content_end -= 1; }
            }
            let inner = src[j..content_end].trim().to_string();
            match kind {
                b'{' => out.push(Raw::Var { src: inner, lstrip, rstrip }),
                b'%' => out.push(Raw::Block { src: inner, lstrip, rstrip }),
                _ => out.push(Raw::Comment { lstrip, rstrip }),
            }
            i = close_at + 2;
            text_start = i;
        } else {
            i += 1;
        }
    }
    if text_start < n { out.push(Raw::Text(src[text_start..].to_string())); }
    out
}

/// Apply whitespace control (transformers defaults trim_blocks + lstrip_blocks,
/// plus explicit `-`/`+` markers) and return clean (Text|Var|Block) tokens.
enum Tok { Text(String), Var(String), Block(String) }

fn lex(src: &str) -> Vec<Tok> {
    let raw = lex_raw(src);
    // Convert to owned strings so we can mutate adjacent text.
    #[derive(Clone)]
    enum Item { Text(String), Var(String, bool, bool), Block(String, bool, bool), Comment(bool, bool) }
    let mut items: Vec<Item> = raw.into_iter().map(|r| match r {
        Raw::Text(t) => Item::Text(t),
        Raw::Var { src, lstrip, rstrip } => Item::Var(src, lstrip, rstrip),
        Raw::Block { src, lstrip, rstrip } => Item::Block(src, lstrip, rstrip),
        Raw::Comment { lstrip, rstrip } => Item::Comment(lstrip, rstrip),
    }).collect();

    // First pass: left-trim of a tag affects the PREVIOUS text item.
    for idx in 0..items.len() {
        let (lstrip, is_block_or_comment) = match &items[idx] {
            Item::Var(_, l, _) => (*l, false),
            Item::Block(_, l, _) => (*l, true),
            Item::Comment(l, _) => (*l, true),
            Item::Text(_) => continue,
        };
        if idx == 0 { continue; }
        if let Item::Text(prev) = &mut items[idx - 1] {
            if lstrip {
                let trimmed = prev.trim_end();
                prev.truncate(trimmed.len());
            } else if is_block_or_comment {
                // lstrip_blocks: strip spaces/tabs from line start up to the tag.
                if let Some(nl) = prev.rfind('\n') {
                    let tail = &prev[nl + 1..];
                    if tail.chars().all(|c| c == ' ' || c == '\t') {
                        prev.truncate(nl + 1);
                    }
                } else if prev.chars().all(|c| c == ' ' || c == '\t') {
                    prev.clear();
                }
            }
        }
    }
    // Second pass: right-trim of a tag affects the NEXT text item.
    for idx in 0..items.len() {
        let (rstrip, is_block_or_comment) = match &items[idx] {
            Item::Var(_, _, r) => (*r, false),
            Item::Block(_, _, r) => (*r, true),
            Item::Comment(_, r) => (*r, true),
            Item::Text(_) => continue,
        };
        if idx + 1 >= items.len() { continue; }
        if let Item::Text(next) = &mut items[idx + 1] {
            if rstrip {
                let trimmed = next.trim_start();
                *next = trimmed.to_string();
            } else if is_block_or_comment {
                // trim_blocks: remove a single trailing newline right after a tag.
                if let Some(rest) = next.strip_prefix("\r\n") { *next = rest.to_string(); }
                else if let Some(rest) = next.strip_prefix('\n') { *next = rest.to_string(); }
            }
        }
    }

    items.into_iter().filter_map(|it| match it {
        Item::Text(t) => if t.is_empty() { None } else { Some(Tok::Text(t)) },
        Item::Var(s, _, _) => Some(Tok::Var(s)),
        Item::Block(s, _, _) => Some(Tok::Block(s)),
        Item::Comment(_, _) => None,
    }).collect()
}

// ─────────────────────── Expression lexer ───────────────────────

#[derive(Debug, Clone, PartialEq)]
enum ETok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Op(String),
    End,
}

fn lex_expr(src: &str) -> Vec<ETok> {
    let b: Vec<char> = src.chars().collect();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = b[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '\'' || c == '"' {
            let quote = c; i += 1;
            let mut s = String::new();
            while i < n && b[i] != quote {
                if b[i] == '\\' && i + 1 < n {
                    i += 1;
                    s.push(match b[i] {
                        'n' => '\n', 't' => '\t', 'r' => '\r', '\\' => '\\',
                        '\'' => '\'', '"' => '"', '0' => '\0',
                        other => other,
                    });
                } else {
                    s.push(b[i]);
                }
                i += 1;
            }
            i += 1; // closing quote
            out.push(ETok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < n && (b[i].is_ascii_digit() || (b[i] == '.' && i + 1 < n && b[i + 1].is_ascii_digit())) {
                if b[i] == '.' { is_float = true; }
                i += 1;
            }
            let lit: String = b[start..i].iter().collect();
            if is_float { out.push(ETok::Float(lit.parse().unwrap_or(0.0))); }
            else { out.push(ETok::Int(lit.parse().unwrap_or(0))); }
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < n && (b[i].is_alphanumeric() || b[i] == '_') { i += 1; }
            out.push(ETok::Ident(b[start..i].iter().collect()));
            continue;
        }
        // multi-char operators
        let two: String = b[i..(i + 2).min(n)].iter().collect();
        if ["==", "!=", "<=", ">=", "//", "**"].contains(&two.as_str()) {
            out.push(ETok::Op(two)); i += 2; continue;
        }
        out.push(ETok::Op(c.to_string())); i += 1;
    }
    out.push(ETok::End);
    out
}

// ─────────────────────── Expression parser ───────────────────────

struct EParser { toks: Vec<ETok>, pos: usize }

impl EParser {
    fn new(src: &str) -> Self { EParser { toks: lex_expr(src), pos: 0 } }
    fn peek(&self) -> &ETok { &self.toks[self.pos] }
    fn next(&mut self) -> ETok { let t = self.toks[self.pos].clone(); self.pos += 1; t }
    fn is_op(&self, s: &str) -> bool { matches!(self.peek(), ETok::Op(o) if o == s) }
    fn is_kw(&self, s: &str) -> bool { matches!(self.peek(), ETok::Ident(o) if o == s) }
    fn eat_op(&mut self, s: &str) -> bool { if self.is_op(s) { self.pos += 1; true } else { false } }
    fn eat_kw(&mut self, s: &str) -> bool { if self.is_kw(s) { self.pos += 1; true } else { false } }

    fn parse(&mut self) -> Expr { self.ternary() }

    fn ternary(&mut self) -> Expr {
        let then = self.or();
        if self.eat_kw("if") {
            let cond = self.or();
            let els = if self.eat_kw("else") { self.ternary() } else { Expr::Const(Value::Undefined) };
            return Expr::Ternary(Box::new(then), Box::new(cond), Box::new(els));
        }
        then
    }

    fn or(&mut self) -> Expr {
        let mut e = self.and();
        while self.eat_kw("or") { e = Expr::Or(Box::new(e), Box::new(self.and())); }
        e
    }
    fn and(&mut self) -> Expr {
        let mut e = self.not_();
        while self.eat_kw("and") { e = Expr::And(Box::new(e), Box::new(self.not_())); }
        e
    }
    fn not_(&mut self) -> Expr {
        if self.eat_kw("not") { return Expr::Not(Box::new(self.not_())); }
        self.compare()
    }
    fn compare(&mut self) -> Expr {
        let lhs = self.concat();
        let mut ops: Vec<(String, Expr)> = Vec::new();
        loop {
            if let ETok::Op(o) = self.peek().clone() {
                if ["==", "!=", "<", ">", "<=", ">="].contains(&o.as_str()) {
                    self.pos += 1;
                    ops.push((o, self.concat()));
                    continue;
                }
            }
            if self.is_kw("in") { self.pos += 1; ops.push(("in".into(), self.concat())); continue; }
            if self.is_kw("not") && matches!(self.toks.get(self.pos + 1), Some(ETok::Ident(s)) if s == "in") {
                self.pos += 2; ops.push(("not in".into(), self.concat())); continue;
            }
            if self.is_kw("is") {
                self.pos += 1;
                let negated = self.eat_kw("not");
                let name = if let ETok::Ident(s) = self.next() { s } else { String::new() };
                let mut args = Vec::new();
                if self.eat_op("(") { args = self.call_args(); }
                else if !self.at_expr_end() && !self.is_kw("and") && !self.is_kw("or") && !self.is_kw("else") {
                    // single-arg test form: `x is equalto y`
                    if matches!(self.peek(), ETok::Ident(_) | ETok::Int(_) | ETok::Float(_) | ETok::Str(_))
                        || self.is_op("(") {
                        args.push(Arg::Pos(self.concat()));
                    }
                }
                return Expr::Test(Box::new(if ops.is_empty() { lhs } else { Expr::Compare(Box::new(lhs), ops) }), negated, name, args);
            }
            break;
        }
        if ops.is_empty() { lhs } else { Expr::Compare(Box::new(lhs), ops) }
    }
    fn at_expr_end(&self) -> bool { matches!(self.peek(), ETok::End) }

    fn concat(&mut self) -> Expr {
        let mut e = self.add();
        while self.eat_op("~") { e = Expr::Bin("~".into(), Box::new(e), Box::new(self.add())); }
        e
    }
    fn add(&mut self) -> Expr {
        let mut e = self.mul();
        loop {
            if self.eat_op("+") { e = Expr::Bin("+".into(), Box::new(e), Box::new(self.mul())); }
            else if self.eat_op("-") { e = Expr::Bin("-".into(), Box::new(e), Box::new(self.mul())); }
            else { break; }
        }
        e
    }
    fn mul(&mut self) -> Expr {
        let mut e = self.unary();
        loop {
            if self.eat_op("*") { e = Expr::Bin("*".into(), Box::new(e), Box::new(self.unary())); }
            else if self.eat_op("//") { e = Expr::Bin("//".into(), Box::new(e), Box::new(self.unary())); }
            else if self.eat_op("/") { e = Expr::Bin("/".into(), Box::new(e), Box::new(self.unary())); }
            else if self.eat_op("%") { e = Expr::Bin("%".into(), Box::new(e), Box::new(self.unary())); }
            else { break; }
        }
        e
    }
    fn unary(&mut self) -> Expr {
        if self.eat_op("-") { return Expr::Neg(Box::new(self.unary())); }
        if self.eat_op("+") { return self.unary(); }
        self.postfix()
    }
    fn postfix(&mut self) -> Expr {
        let mut e = self.primary();
        loop {
            if self.eat_op(".") {
                let name = if let ETok::Ident(s) = self.next() { s } else { String::new() };
                if self.eat_op("(") {
                    let args = self.call_args();
                    e = Expr::Method(Box::new(e), name, args);
                } else {
                    e = Expr::Attr(Box::new(e), name);
                }
            } else if self.eat_op("[") {
                // `x[i]` or a slice `x[a:b:c]` with any part omitted
                // (`messages[1:]`, `messages[::-1]` — both in stock chat
                // templates; Llama-3 drops its system turn with the first,
                // Qwen3 scans for the last user turn with the second).
                let start = if self.is_op(":") { None } else { Some(Box::new(self.ternary())) };
                if self.eat_op(":") {
                    let stop = if self.is_op(":") || self.is_op("]") { None }
                               else { Some(Box::new(self.ternary())) };
                    let step = if self.eat_op(":") && !self.is_op("]") {
                        Some(Box::new(self.ternary()))
                    } else { None };
                    self.eat_op("]");
                    e = Expr::Slice(Box::new(e), start, stop, step);
                } else {
                    self.eat_op("]");
                    e = Expr::Index(Box::new(e), start.unwrap_or_else(|| Box::new(Expr::Const(Value::Undefined))));
                }
            } else if self.eat_op("(") {
                let args = self.call_args();
                e = Expr::Call(Box::new(e), args);
            } else if self.eat_op("|") {
                let name = if let ETok::Ident(s) = self.next() { s } else { String::new() };
                let mut args = Vec::new();
                if self.eat_op("(") { args = self.call_args(); }
                e = Expr::Filter(Box::new(e), name, args);
            } else { break; }
        }
        e
    }
    fn call_args(&mut self) -> Vec<Arg> {
        let mut args = Vec::new();
        if self.eat_op(")") { return args; }
        loop {
            // kwarg: ident '=' expr  (but not '==')
            if let ETok::Ident(name) = self.peek().clone() {
                if matches!(self.toks.get(self.pos + 1), Some(ETok::Op(o)) if o == "=") {
                    self.pos += 2;
                    args.push(Arg::Kw(name, self.ternary()));
                    if self.eat_op(",") { continue; } else { break; }
                }
            }
            args.push(Arg::Pos(self.ternary()));
            if self.eat_op(",") { continue; } else { break; }
        }
        self.eat_op(")");
        args
    }
    fn primary(&mut self) -> Expr {
        match self.next() {
            ETok::Int(i) => Expr::Const(Value::Int(i)),
            ETok::Float(f) => Expr::Const(Value::Float(f)),
            ETok::Str(s) => Expr::Const(Value::Str(s)),
            ETok::Ident(id) => match id.as_str() {
                "true" | "True" => Expr::Const(Value::Bool(true)),
                "false" | "False" => Expr::Const(Value::Bool(false)),
                "none" | "None" | "null" => Expr::Const(Value::None),
                _ => Expr::Var(id),
            },
            ETok::Op(o) if o == "(" => {
                let e = self.ternary();
                if self.eat_op(",") {
                    // tuple → represent as list
                    let mut items = vec![e];
                    while !self.is_op(")") && !self.at_expr_end() {
                        items.push(self.ternary());
                        if !self.eat_op(",") { break; }
                    }
                    self.eat_op(")");
                    Expr::List(items)
                } else { self.eat_op(")"); e }
            }
            ETok::Op(o) if o == "[" => {
                let mut items = Vec::new();
                if !self.is_op("]") {
                    loop {
                        items.push(self.ternary());
                        if !self.eat_op(",") { break; }
                        if self.is_op("]") { break; }
                    }
                }
                self.eat_op("]");
                Expr::List(items)
            }
            ETok::Op(o) if o == "{" => {
                let mut pairs = Vec::new();
                if !self.is_op("}") {
                    loop {
                        let k = self.ternary();
                        self.eat_op(":");
                        let v = self.ternary();
                        pairs.push((k, v));
                        if !self.eat_op(",") { break; }
                        if self.is_op("}") { break; }
                    }
                }
                self.eat_op("}");
                Expr::Dict(pairs)
            }
            _ => Expr::Const(Value::Undefined),
        }
    }
}

fn parse_expr(src: &str) -> Expr { EParser::new(src).parse() }

// ─────────────────────── Statement parser ───────────────────────

struct Parser { toks: Vec<Tok>, pos: usize }

impl Parser {
    fn keyword(src: &str) -> (String, String) {
        let src = src.trim();
        match src.find(char::is_whitespace) {
            Some(i) => (src[..i].to_string(), src[i..].trim().to_string()),
            None => (src.to_string(), String::new()),
        }
    }

    /// Parse until one of `terminators` (block keywords) is seen at top level.
    /// Returns (nodes, terminator_keyword, terminator_full_src).
    fn parse_until(&mut self, terminators: &[&str]) -> (Vec<Node>, String, String) {
        let mut nodes = Vec::new();
        while self.pos < self.toks.len() {
            match &self.toks[self.pos] {
                Tok::Text(t) => { nodes.push(Node::Text(t.clone())); self.pos += 1; }
                Tok::Var(s) => { let e = parse_expr(s); nodes.push(Node::Output(e)); self.pos += 1; }
                Tok::Block(src) => {
                    let (kw, rest) = Self::keyword(src);
                    if terminators.contains(&kw.as_str()) {
                        let full = src.clone();
                        self.pos += 1;
                        return (nodes, kw, full);
                    }
                    self.pos += 1;
                    match kw.as_str() {
                        "if" => nodes.push(self.parse_if(&rest)),
                        "for" => nodes.push(self.parse_for(&rest)),
                        "set" => nodes.push(self.parse_set(&rest)),
                        "macro" => nodes.push(self.parse_macro(&rest)),
                        "do" => nodes.push(Node::Do(parse_expr(&rest))),
                        "generation" | "endgeneration" => { /* transparent */ }
                        "filter" => {
                            // {% filter X %}...{% endfilter %} → render body, ignore filter
                            let (body, _, _) = self.parse_until(&["endfilter"]);
                            nodes.extend(body);
                        }
                        "call" => {
                            let (_body, _, _) = self.parse_until(&["endcall"]);
                        }
                        // unknown block: skip gracefully
                        _ => {}
                    }
                }
            }
        }
        (nodes, String::new(), String::new())
    }

    fn parse_if(&mut self, cond_src: &str) -> Node {
        let mut branches: Vec<(Expr, Vec<Node>)> = Vec::new();
        let mut else_body: Option<Vec<Node>> = None;
        let mut cond = parse_expr(cond_src);
        loop {
            let (body, term, full) = self.parse_until(&["elif", "else", "endif"]);
            branches.push((cond.clone(), body));
            match term.as_str() {
                "elif" => { let (_, rest) = Self::keyword(&full); cond = parse_expr(&rest); }
                "else" => {
                    let (eb, _, _) = self.parse_until(&["endif"]);
                    else_body = Some(eb);
                    break;
                }
                _ => break, // endif or EOF
            }
        }
        Node::If(branches, else_body)
    }

    fn parse_for(&mut self, rest: &str) -> Node {
        // forms: "<targets> in <iter>" optionally "... if <cond>"
        let in_pos = find_kw(rest, "in");
        let (targets_src, after) = match in_pos {
            Some(p) => (rest[..p].to_string(), rest[p + 2..].to_string()),
            None => (rest.to_string(), String::new()),
        };
        let targets: Vec<String> = targets_src.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        // optional trailing "if <cond>"
        let (iter_src, cond_src) = match find_kw(&after, "if") {
            Some(p) => (after[..p].trim().to_string(), Some(after[p + 2..].trim().to_string())),
            None => (after.trim().to_string(), None),
        };
        let iter = parse_expr(&iter_src);
        let cond = cond_src.map(|c| parse_expr(&c));
        let (body, term, _) = self.parse_until(&["else", "endfor"]);
        let else_body = if term == "else" {
            let (eb, _, _) = self.parse_until(&["endfor"]);
            Some(eb)
        } else { None };
        Node::For { targets, iter, cond, body, else_body }
    }

    fn parse_set(&mut self, rest: &str) -> Node {
        if let Some(eq) = find_top_eq(rest) {
            let target = parse_expr(rest[..eq].trim());
            let value = parse_expr(rest[eq + 1..].trim());
            Node::Set { target, value }
        } else {
            let target = parse_expr(rest.trim());
            let (body, _, _) = self.parse_until(&["endset"]);
            Node::SetBlock { target, body }
        }
    }

    fn parse_macro(&mut self, rest: &str) -> Node {
        // name(params)
        let (name, params) = match rest.find('(') {
            Some(p) => {
                let name = rest[..p].trim().to_string();
                let close = rest.rfind(')').unwrap_or(rest.len());
                let params_src = &rest[p + 1..close.min(rest.len()).max(p + 1)];
                let mut params = Vec::new();
                for part in split_args(params_src) {
                    let part = part.trim();
                    if part.is_empty() { continue; }
                    if let Some(eq) = find_top_eq(part) {
                        params.push((part[..eq].trim().to_string(), Some(parse_expr(part[eq + 1..].trim()))));
                    } else {
                        params.push((part.to_string(), None));
                    }
                }
                (name, params)
            }
            None => (rest.trim().to_string(), Vec::new()),
        };
        let (body, _, _) = self.parse_until(&["endmacro"]);
        Node::Macro { name, params, body }
    }
}

/// Find a top-level keyword (surrounded by word boundaries, not inside quotes/parens).
fn find_kw(s: &str, kw: &str) -> Option<usize> {
    let b: Vec<char> = s.chars().collect();
    let kwc: Vec<char> = kw.chars().collect();
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if let Some(q) = in_str {
            if c == q { in_str = None; }
            i += 1; continue;
        }
        match c {
            '\'' | '"' => { in_str = Some(c); i += 1; continue; }
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth == 0 && i + kwc.len() <= b.len() && b[i..i + kwc.len()] == kwc[..] {
            let before_ok = i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '_');
            let after_idx = i + kwc.len();
            let after_ok = after_idx >= b.len() || !(b[after_idx].is_alphanumeric() || b[after_idx] == '_');
            if before_ok && after_ok {
                // byte offset
                return Some(s.char_indices().nth(i).map(|(bi, _)| bi).unwrap_or(i));
            }
        }
        i += 1;
    }
    None
}

/// Find a top-level `=` that is NOT part of `==`, `!=`, `<=`, `>=`.
fn find_top_eq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if let Some(q) = in_str { if c == q { in_str = None; } i += 1; continue; }
        match c {
            b'\'' | b'"' => in_str = Some(c),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { b[i - 1] } else { 0 };
                let next = if i + 1 < b.len() { b[i + 1] } else { 0 };
                if next != b'=' && prev != b'!' && prev != b'<' && prev != b'>' && prev != b'=' {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Split a comma-separated arg list at top level.
fn split_args(s: &str) -> Vec<String> {
    let b: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut start = 0usize;
    for i in 0..b.len() {
        let c = b[i];
        if let Some(q) = in_str { if c == q { in_str = None; } continue; }
        match c {
            '\'' | '"' => in_str = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(b[start..i].iter().collect());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= b.len() { out.push(b[start..].iter().collect()); }
    out
}

// ─────────────────────────── Evaluator ───────────────────────────

struct State {
    scopes: Vec<BTreeMap<String, Value>>,
    macros: BTreeMap<String, Macro>,
    out: String,
    error: Option<String>,
    steps: u64,
}

const MAX_STEPS: u64 = 5_000_000;

impl State {
    fn lookup(&self, name: &str) -> Value {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) { return v.clone(); }
        }
        Value::Undefined
    }
    fn set_local(&mut self, name: &str, val: Value) {
        self.scopes.last_mut().unwrap().insert(name.to_string(), val);
    }
    /// Set into the scope where `name` already lives (for namespace mutation),
    /// else into the top scope.
    fn set_existing(&mut self, name: &str, val: Value) {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) { scope.insert(name.to_string(), val); return; }
        }
        self.set_local(name, val);
    }
    fn get_var_mut(&mut self, name: &str) -> Option<&mut Value> {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) { return scope.get_mut(name); }
        }
        None
    }

    fn render_nodes(&mut self, nodes: &[Node]) {
        for node in nodes {
            if self.error.is_some() { return; }
            self.render_node(node);
        }
    }

    fn render_node(&mut self, node: &Node) {
        self.steps += 1;
        if self.steps > MAX_STEPS { self.error = Some("template step limit exceeded".into()); return; }
        match node {
            Node::Text(t) => self.out.push_str(t),
            Node::Output(e) => { let v = self.eval(e); self.out.push_str(&v.render()); }
            Node::If(branches, else_body) => {
                for (cond, body) in branches {
                    if self.eval(cond).truthy() { self.render_nodes(body); return; }
                }
                if let Some(eb) = else_body { self.render_nodes(eb); }
            }
            Node::For { targets, iter, cond, body, else_body } => {
                let seq = self.eval(iter);
                let items: Vec<Value> = match seq {
                    Value::List(l) => l,
                    Value::Map(m) => m.keys().map(|k| Value::Str(k.clone())).collect(),
                    Value::Str(s) => s.chars().map(|c| Value::Str(c.to_string())).collect(),
                    _ => Vec::new(),
                };
                // pre-filter for the optional `if`
                let filtered: Vec<Value> = if let Some(c) = cond {
                    let mut keep = Vec::new();
                    for it in &items {
                        self.scopes.push(BTreeMap::new());
                        self.bind_targets(targets, it);
                        let ok = self.eval(c).truthy();
                        self.scopes.pop();
                        if ok { keep.push(it.clone()); }
                    }
                    keep
                } else { items };

                if filtered.is_empty() {
                    if let Some(eb) = else_body { self.render_nodes(eb); }
                    return;
                }
                let len = filtered.len();
                for (i, it) in filtered.iter().enumerate() {
                    self.scopes.push(BTreeMap::new());
                    self.bind_targets(targets, it);
                    let mut loopm = JMap::new();
                    loopm.insert("index0".into(), Value::Int(i as i64));
                    loopm.insert("index".into(), Value::Int(i as i64 + 1));
                    loopm.insert("revindex".into(), Value::Int((len - i) as i64));
                    loopm.insert("revindex0".into(), Value::Int((len - i - 1) as i64));
                    loopm.insert("first".into(), Value::Bool(i == 0));
                    loopm.insert("last".into(), Value::Bool(i + 1 == len));
                    loopm.insert("length".into(), Value::Int(len as i64));
                    self.set_local("loop", Value::Map(loopm));
                    self.render_nodes(body);
                    self.scopes.pop();
                    if self.error.is_some() { return; }
                }
            }
            Node::Set { target, value } => {
                let v = self.eval(value);
                self.assign(target, v);
            }
            Node::SetBlock { target, body } => {
                let saved = std::mem::take(&mut self.out);
                self.render_nodes(body);
                let captured = std::mem::replace(&mut self.out, saved);
                self.assign(target, Value::Str(captured));
            }
            Node::Macro { name, params, body } => {
                self.macros.insert(name.clone(), Macro { params: params.clone(), body: body.clone() });
            }
            Node::Do(e) => { let _ = self.eval(e); }
        }
    }

    fn bind_targets(&mut self, targets: &[String], val: &Value) {
        if targets.len() == 1 {
            self.set_local(&targets[0], val.clone());
        } else {
            // tuple unpack
            if let Value::List(items) = val {
                for (i, t) in targets.iter().enumerate() {
                    self.set_local(t, items.get(i).cloned().unwrap_or(Value::Undefined));
                }
            } else {
                for t in targets { self.set_local(t, Value::Undefined); }
            }
        }
    }

    /// Assignment target: `name`, `name.attr`, `name['k']`.
    fn assign(&mut self, target: &Expr, val: Value) {
        match target {
            Expr::Var(name) => self.set_existing(name, val),
            Expr::Attr(base, attr) => {
                if let Expr::Var(root) = base.as_ref() {
                    if let Some(Value::Map(m)) = self.get_var_mut(root) {
                        m.insert(attr.clone(), val);
                        return;
                    }
                }
                // generic deep set
                self.deep_set(target, val);
            }
            Expr::Index(base, key) => {
                let k = self.eval(key).render();
                if let Expr::Var(root) = base.as_ref() {
                    if let Some(Value::Map(m)) = self.get_var_mut(root) {
                        m.insert(k, val);
                        return;
                    }
                }
                self.deep_set(target, val);
            }
            _ => {}
        }
    }

    fn deep_set(&mut self, _target: &Expr, _val: Value) { /* best-effort no-op for deep paths */ }

    // ───────────── expression evaluation ─────────────

    fn eval(&mut self, e: &Expr) -> Value {
        self.steps += 1;
        if self.steps > MAX_STEPS { self.error = Some("template step limit exceeded".into()); return Value::Undefined; }
        match e {
            Expr::Const(v) => v.clone(),
            Expr::Var(name) => match name.as_str() {
                "loop" => self.lookup("loop"),
                _ => self.lookup(name),
            },
            Expr::Attr(base, attr) => {
                let b = self.eval(base);
                // a few pseudo-properties on strings/lists handled in methods;
                // attribute access is map/keyed only
                b.get(&Value::Str(attr.clone()))
            }
            Expr::Index(base, key) => {
                let b = self.eval(base);
                let k = self.eval(key);
                b.get(&k)
            }
            Expr::Slice(base, start, stop, step) => {
                let b = self.eval(base);
                let mut num = |x: &Option<Box<Expr>>| -> Option<i64> {
                    x.as_ref().and_then(|e| self.eval(e).as_f64()).map(|f| f as i64)
                };
                let (a, z, st) = (num(start), num(stop), num(step).unwrap_or(1));
                match b {
                    Value::List(l) => Value::List(py_slice(&l, a, z, st)),
                    Value::Str(s) => {
                        let chars: Vec<char> = s.chars().collect();
                        Value::Str(py_slice(&chars, a, z, st).into_iter().collect())
                    }
                    _ => Value::Undefined,
                }
            }
            Expr::List(items) => Value::List(items.iter().map(|i| self.eval(i)).collect()),
            Expr::Dict(pairs) => {
                let mut m = JMap::new();
                for (k, v) in pairs {
                    let key = self.eval(k).render();
                    let val = self.eval(v);
                    m.insert(key, val);
                }
                Value::Map(m)
            }
            Expr::Neg(x) => match self.eval(x) {
                Value::Int(i) => Value::Int(-i),
                Value::Float(f) => Value::Float(-f),
                _ => Value::Undefined,
            },
            Expr::Not(x) => Value::Bool(!self.eval(x).truthy()),
            Expr::And(a, b) => { let av = self.eval(a); if !av.truthy() { av } else { self.eval(b) } }
            Expr::Or(a, b) => { let av = self.eval(a); if av.truthy() { av } else { self.eval(b) } }
            Expr::Bin(op, a, b) => {
                let av = self.eval(a); let bv = self.eval(b);
                self.binop(op, av, bv)
            }
            Expr::Compare(first, rest) => {
                let mut left = self.eval(first);
                for (op, rhs_e) in rest {
                    let right = self.eval(rhs_e);
                    let ok = self.compare(op, &left, &right);
                    if !ok { return Value::Bool(false); }
                    left = right;
                }
                Value::Bool(true)
            }
            Expr::Test(base, negated, name, args) => {
                let v = self.eval(base);
                let arg_vals: Vec<Value> = args.iter().filter_map(|a| if let Arg::Pos(e) = a { Some(self.eval(e)) } else { None }).collect();
                let r = self.run_test(name, &v, &arg_vals);
                Value::Bool(if *negated { !r } else { r })
            }
            Expr::Filter(base, name, args) => {
                let v = self.eval(base);
                let arg_vals: Vec<Value> = args.iter().filter_map(|a| if let Arg::Pos(e) = a { Some(self.eval(e)) } else { None }).collect();
                self.run_filter(name, v, &arg_vals)
            }
            Expr::Method(base, name, args) => {
                let recv = self.eval(base);
                let arg_vals: Vec<Value> = args.iter().filter_map(|a| if let Arg::Pos(e) = a { Some(self.eval(e)) } else { None }).collect();
                // mutating methods on a named variable (append)
                if name == "append" {
                    if let Expr::Var(root) = base.as_ref() {
                        if let Some(Value::List(l)) = self.get_var_mut(root) {
                            if let Some(v) = arg_vals.into_iter().next() { l.push(v); }
                            return Value::None;
                        }
                    }
                }
                self.run_method(name, recv, &arg_vals)
            }
            Expr::Call(callee, args) => self.eval_call(callee, args),
            Expr::Ternary(then, cond, els) => {
                if self.eval(cond).truthy() { self.eval(then) } else { self.eval(els) }
            }
        }
    }

    fn eval_call(&mut self, callee: &Expr, args: &[Arg]) -> Value {
        // builtins + macros, dispatched by name
        if let Expr::Var(name) = callee {
            let pos: Vec<Value> = args.iter().filter_map(|a| if let Arg::Pos(e) = a { Some(self.eval(e)) } else { None }).collect();
            let kw: Vec<(String, Value)> = args.iter().filter_map(|a| if let Arg::Kw(k, e) = a { Some((k.clone(), self.eval(e))) } else { None }).collect();
            match name.as_str() {
                "range" => {
                    let (start, stop, step) = match pos.len() {
                        1 => (0i64, pos[0].as_f64().unwrap_or(0.0) as i64, 1i64),
                        2 => (pos[0].as_f64().unwrap_or(0.0) as i64, pos[1].as_f64().unwrap_or(0.0) as i64, 1),
                        3 => (pos[0].as_f64().unwrap_or(0.0) as i64, pos[1].as_f64().unwrap_or(0.0) as i64, pos[2].as_f64().unwrap_or(1.0) as i64),
                        _ => (0, 0, 1),
                    };
                    let mut v = Vec::new();
                    if step != 0 {
                        let mut i = start;
                        while (step > 0 && i < stop) || (step < 0 && i > stop) { v.push(Value::Int(i)); i += step; }
                    }
                    return Value::List(v);
                }
                "namespace" => {
                    let mut m = JMap::new();
                    for (k, v) in kw { m.insert(k, v); }
                    return Value::Map(m);
                }
                "dict" => {
                    let mut m = JMap::new();
                    for (k, v) in kw { m.insert(k, v); }
                    return Value::Map(m);
                }
                "raise_exception" => {
                    let msg = pos.get(0).map(|v| v.render()).unwrap_or_default();
                    self.error = Some(msg);
                    return Value::Undefined;
                }
                "strftime_now" => { return Value::Str(String::new()); }
                _ => {
                    if let Some(mac) = self.macros.get(name).cloned() {
                        return self.call_macro(&mac, pos, kw);
                    }
                }
            }
            return Value::Undefined;
        }
        // method-style call already handled by Method; fall through
        Value::Undefined
    }

    fn call_macro(&mut self, mac: &Macro, pos: Vec<Value>, kw: Vec<(String, Value)>) -> Value {
        self.scopes.push(BTreeMap::new());
        for (i, (pname, default)) in mac.params.iter().enumerate() {
            let val = if let Some(v) = pos.get(i).cloned() { v }
                else if let Some((_, v)) = kw.iter().find(|(k, _)| k == pname) { v.clone() }
                else if let Some(d) = default { self.eval(d) }
                else { Value::Undefined };
            self.set_local(pname, val);
        }
        let saved = std::mem::take(&mut self.out);
        let body = mac.body.clone();
        self.render_nodes(&body);
        let captured = std::mem::replace(&mut self.out, saved);
        self.scopes.pop();
        Value::Str(captured)
    }

    fn binop(&mut self, op: &str, a: Value, b: Value) -> Value {
        match op {
            "~" => Value::Str(format!("{}{}", a.render(), b.render())),
            "+" => match (&a, &b) {
                (Value::Str(_), _) | (_, Value::Str(_)) => Value::Str(format!("{}{}", a.render(), b.render())),
                (Value::List(x), Value::List(y)) => { let mut v = x.clone(); v.extend(y.clone()); Value::List(v) }
                _ => num_op(&a, &b, |x, y| x + y),
            },
            "-" => num_op(&a, &b, |x, y| x - y),
            "*" => match (&a, &b) {
                (Value::Str(s), _) => Value::Str(s.repeat(b.as_f64().unwrap_or(0.0) as usize)),
                _ => num_op(&a, &b, |x, y| x * y),
            },
            "/" => num_op(&a, &b, |x, y| if y != 0.0 { x / y } else { 0.0 }),
            "//" => {
                let x = a.as_f64().unwrap_or(0.0); let y = b.as_f64().unwrap_or(1.0);
                Value::Int(if y != 0.0 { (x / y).floor() as i64 } else { 0 })
            }
            "%" => {
                let x = a.as_f64().unwrap_or(0.0); let y = b.as_f64().unwrap_or(1.0);
                if a.as_f64().map_or(false, |v| v.fract() == 0.0) && b.as_f64().map_or(false, |v| v.fract() == 0.0) && y != 0.0 {
                    Value::Int((x as i64).rem_euclid(y as i64))
                } else { Value::Float(if y != 0.0 { x % y } else { 0.0 }) }
            }
            _ => Value::Undefined,
        }
    }

    fn compare(&self, op: &str, a: &Value, b: &Value) -> bool {
        match op {
            "==" => a.loose_eq(b),
            "!=" => !a.loose_eq(b),
            "in" => value_contains(b, a),
            "not in" => !value_contains(b, a),
            "<" | ">" | "<=" | ">=" => {
                match (a.as_f64(), b.as_f64()) {
                    (Some(x), Some(y)) => match op { "<" => x < y, ">" => x > y, "<=" => x <= y, _ => x >= y },
                    _ => {
                        // string ordering
                        if let (Value::Str(x), Value::Str(y)) = (a, b) {
                            match op { "<" => x < y, ">" => x > y, "<=" => x <= y, _ => x >= y }
                        } else { false }
                    }
                }
            }
            _ => false,
        }
    }

    fn run_test(&self, name: &str, v: &Value, args: &[Value]) -> bool {
        match name {
            "defined" => !matches!(v, Value::Undefined),
            "undefined" => matches!(v, Value::Undefined),
            "none" | "null" => matches!(v, Value::None),
            "string" => matches!(v, Value::Str(_)),
            "number" | "integer" | "float" => matches!(v, Value::Int(_) | Value::Float(_)),
            "boolean" => matches!(v, Value::Bool(_)),
            "mapping" => matches!(v, Value::Map(_)),
            "sequence" | "iterable" => matches!(v, Value::List(_) | Value::Str(_) | Value::Map(_)),
            "true" => matches!(v, Value::Bool(true)),
            "false" => matches!(v, Value::Bool(false)),
            "equalto" | "eq" | "sameas" => args.get(0).map_or(false, |a| v.loose_eq(a)),
            "in" => args.get(0).map_or(false, |a| value_contains(a, v)),
            "lower" => matches!(v, Value::Str(s) if s.chars().all(|c| !c.is_uppercase())),
            "upper" => matches!(v, Value::Str(s) if s.chars().all(|c| !c.is_lowercase())),
            _ => v.truthy(),
        }
    }

    fn run_filter(&mut self, name: &str, v: Value, args: &[Value]) -> Value {
        match name {
            "trim" => Value::Str(v.render().trim().to_string()),
            "lower" => Value::Str(v.render().to_lowercase()),
            "upper" => Value::Str(v.render().to_uppercase()),
            "capitalize" => { let s = v.render(); let mut c = s.chars(); Value::Str(match c.next() { Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(), None => String::new() }) }
            "title" => Value::Str(title_case(&v.render())),
            "length" | "count" => match &v {
                Value::List(l) => Value::Int(l.len() as i64),
                Value::Map(m) => Value::Int(m.len() as i64),
                Value::Str(s) => Value::Int(s.chars().count() as i64),
                _ => Value::Int(0),
            },
            "default" | "d" => {
                let use_default = match &v {
                    Value::Undefined => true,
                    _ => args.get(1).map_or(false, |b| b.truthy()) && !v.truthy(),
                };
                if use_default { args.get(0).cloned().unwrap_or(Value::Str(String::new())) } else { v }
            }
            "replace" => {
                let s = v.render();
                let from = args.get(0).map(|a| a.render()).unwrap_or_default();
                let to = args.get(1).map(|a| a.render()).unwrap_or_default();
                Value::Str(s.replace(&from, &to))
            }
            "join" => {
                let sep = args.get(0).map(|a| a.render()).unwrap_or_default();
                if let Value::List(l) = &v {
                    Value::Str(l.iter().map(|x| x.render()).collect::<Vec<_>>().join(&sep))
                } else { v }
            }
            "tojson" => {
                let indent = match args.get(0) { Some(Value::Int(n)) if *n > 0 => Some(*n as usize), _ => None };
                let mut out = String::new();
                py_dumps(&v, indent, 0, &mut out);
                Value::Str(out)
            }
            "string" => Value::Str(v.render()),
            "int" => Value::Int(v.as_f64().unwrap_or(0.0) as i64),
            "float" => Value::Float(v.as_f64().unwrap_or(0.0)),
            "list" => match v { Value::List(_) => v, Value::Str(s) => Value::List(s.chars().map(|c| Value::Str(c.to_string())).collect()), Value::Map(m) => Value::List(m.keys().map(|k| Value::Str(k.clone())).collect()), _ => Value::List(vec![]) },
            "first" => match &v { Value::List(l) => l.first().cloned().unwrap_or(Value::Undefined), Value::Str(s) => s.chars().next().map(|c| Value::Str(c.to_string())).unwrap_or(Value::Undefined), _ => Value::Undefined },
            "last" => match &v { Value::List(l) => l.last().cloned().unwrap_or(Value::Undefined), Value::Str(s) => s.chars().last().map(|c| Value::Str(c.to_string())).unwrap_or(Value::Undefined), _ => Value::Undefined },
            "reverse" => match v { Value::List(mut l) => { l.reverse(); Value::List(l) }, Value::Str(s) => Value::Str(s.chars().rev().collect()), other => other },
            "length_is" => v,
            "trim_blocks" => v,
            "safe" | "e" | "escape" | "forceescape" => v,
            "items" => match &v { Value::Map(m) => Value::List(m.iter().map(|(k, val)| Value::List(vec![Value::Str(k.clone()), val.clone()])).collect()), _ => Value::List(vec![]) },
            "selectattr" => {
                // basic: selectattr('attr') keeps items whose attr is truthy
                if let (Value::List(l), Some(attr)) = (&v, args.get(0)) {
                    let an = attr.render();
                    Value::List(l.iter().filter(|it| it.get(&Value::Str(an.clone())).truthy()).cloned().collect())
                } else { v }
            }
            "map" => v,
            _ => v,
        }
    }

    fn run_method(&mut self, name: &str, recv: Value, args: &[Value]) -> Value {
        match (&recv, name) {
            (Value::Str(s), "strip") => Value::Str(strip_arg(s, args, 0)),
            (Value::Str(s), "lstrip") => Value::Str(lstrip_arg(s, args)),
            (Value::Str(s), "rstrip") => Value::Str(rstrip_arg(s, args)),
            (Value::Str(s), "upper") => Value::Str(s.to_uppercase()),
            (Value::Str(s), "lower") => Value::Str(s.to_lowercase()),
            (Value::Str(s), "title") => Value::Str(title_case(s)),
            (Value::Str(s), "capitalize") => { let mut c = s.chars(); Value::Str(match c.next() { Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(), None => String::new() }) }
            (Value::Str(s), "startswith") => Value::Bool(args.get(0).map_or(false, |a| s.starts_with(&a.render()))),
            (Value::Str(s), "endswith") => Value::Bool(args.get(0).map_or(false, |a| s.ends_with(&a.render()))),
            (Value::Str(s), "split") => {
                let parts: Vec<Value> = match args.get(0) {
                    Some(sep) => s.split(&sep.render()).map(|p| Value::Str(p.to_string())).collect(),
                    None => s.split_whitespace().map(|p| Value::Str(p.to_string())).collect(),
                };
                Value::List(parts)
            }
            (Value::Str(s), "replace") => {
                let from = args.get(0).map(|a| a.render()).unwrap_or_default();
                let to = args.get(1).map(|a| a.render()).unwrap_or_default();
                Value::Str(s.replace(&from, &to))
            }
            (Value::Map(m), "get") => {
                let k = args.get(0).map(|a| a.render()).unwrap_or_default();
                m.get(&k).cloned().or_else(|| args.get(1).cloned()).unwrap_or(Value::None)
            }
            (Value::Map(m), "items") => Value::List(m.iter().map(|(k, val)| Value::List(vec![Value::Str(k.clone()), val.clone()])).collect()),
            (Value::Map(m), "keys") => Value::List(m.keys().map(|k| Value::Str(k.clone())).collect()),
            (Value::Map(m), "values") => Value::List(m.values().cloned().collect()),
            (_, _) => Value::Undefined,
        }
    }
}

fn num_op(a: &Value, b: &Value, f: impl Fn(f64, f64) -> f64) -> Value {
    let x = a.as_f64().unwrap_or(0.0); let y = b.as_f64().unwrap_or(0.0);
    let r = f(x, y);
    let int_in = a.as_f64().map_or(false, |v| v.fract() == 0.0) && b.as_f64().map_or(false, |v| v.fract() == 0.0);
    if int_in && r.fract() == 0.0 { Value::Int(r as i64) } else { Value::Float(r) }
}

fn value_contains(container: &Value, needle: &Value) -> bool {
    match container {
        Value::List(l) => l.iter().any(|x| x.loose_eq(needle)),
        Value::Str(s) => s.contains(&needle.render()),
        Value::Map(m) => m.contains_key(&needle.render()),
        _ => false,
    }
}

fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha { out.extend(c.to_lowercase()); } else { out.extend(c.to_uppercase()); }
            prev_alpha = true;
        } else { out.push(c); prev_alpha = false; }
    }
    out
}

fn strip_arg(s: &str, args: &[Value], _i: usize) -> String {
    match args.get(0) { Some(a) => { let chars = a.render(); s.trim_matches(|c| chars.contains(c)).to_string() } None => s.trim().to_string() }
}
fn lstrip_arg(s: &str, args: &[Value]) -> String {
    match args.get(0) { Some(a) => { let chars = a.render(); s.trim_start_matches(|c| chars.contains(c)).to_string() } None => s.trim_start().to_string() }
}
fn rstrip_arg(s: &str, args: &[Value]) -> String {
    match args.get(0) { Some(a) => { let chars = a.render(); s.trim_end_matches(|c| chars.contains(c)).to_string() } None => s.trim_end().to_string() }
}

// ─────────────────────────── Public API ───────────────────────────

/// A compiled chat template.
pub struct Template { nodes: Vec<Node> }

impl Template {
    /// Parse a Jinja template source.
    pub fn compile(src: &str) -> Template {
        let toks = lex(src);
        let mut p = Parser { toks, pos: 0 };
        let (nodes, _, _) = p.parse_until(&[]);
        Template { nodes }
    }

    /// Render with the given top-level variables. Returns Err on
    /// `raise_exception(...)` or internal limits.
    pub fn render(&self, vars: BTreeMap<String, Value>) -> Result<String, String> {
        let mut st = State {
            scopes: vec![vars],
            macros: BTreeMap::new(),
            out: String::new(),
            error: None,
            steps: 0,
        };
        // hoist macro definitions so forward references work
        for node in &self.nodes {
            if let Node::Macro { name, params, body } = node {
                st.macros.insert(name.clone(), Macro { params: params.clone(), body: body.clone() });
            }
        }
        st.render_nodes(&self.nodes);
        match st.error {
            Some(e) => Err(e),
            None => Ok(st.out),
        }
    }
}

/// Convenience: compile + render in one shot.
pub fn render_template(src: &str, vars: BTreeMap<String, Value>) -> Result<String, String> {
    Template::compile(src).render(vars)
}

// ─────────────────────────────── Tests ───────────────────────────────

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    fn r(src: &str, vars: &[(&str, super::Value)]) -> String {
        let ctx: BTreeMap<String, super::Value> =
            vars.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        super::render_template(src, ctx).unwrap()
    }

    /// Slicing follows Python exactly (expected values from CPython). Before
    /// slices existed, `messages[1:]` produced a list of empty items, so the
    /// Llama-3 template rendered every turn as an empty header — the model
    /// never saw the user's question.
    #[test]
    fn slices_match_python() {
        let l = super::Value::List((0..5).map(super::Value::Int).collect());
        let s = super::Value::Str("hello".into());
        for (src, want) in [
            ("{{ l[1:] | join(',') }}", "1,2,3,4"),
            ("{{ l[::-1] | join(',') }}", "4,3,2,1,0"),
            ("{{ l[:-1] | join(',') }}", "0,1,2,3"),
            ("{{ l[-2:] | join(',') }}", "3,4"),
            ("{{ l[::2] | join(',') }}", "0,2,4"),
            ("{{ l[3:0:-1] | join(',') }}", "3,2,1"),
            ("{{ l[10:] | length }}", "0"),
            ("{{ l[-10:2] | join(',') }}", "0,1"),
            ("{{ s[1:] }}", "ello"),
            ("{{ s[::-1] }}", "olleh"),
            ("{{ s[1:-1] }}", "ell"),
            ("{{ l[2] }}", "2"),
        ] {
            assert_eq!(r(src, &[("l", l.clone()), ("s", s.clone())]), want, "{src}");
        }
    }

    /// The Llama-3 idiom: pull out the system turn, slice it off, loop the rest.
    #[test]
    fn system_turn_split_keeps_user_turn() {
        let m = |role: &str, content: &str| {
            let mut b = super::JMap::new();
            b.insert("role".to_string(), super::Value::Str(role.into()));
            b.insert("content".to_string(), super::Value::Str(content.into()));
            super::Value::Map(b)
        };
        let msgs = super::Value::List(vec![m("system", "SYS"), m("user", "Q?")]);
        let src = "{%- if messages[0]['role'] == 'system' %}{%- set messages = messages[1:] %}{%- endif %}\
                   {%- for message in messages %}<{{ message['role'] }}>{{ message['content'] }}{%- endfor %}\
                   {%- for message in messages[::-1] %}{{ message.role }}{%- endfor %}";
        assert_eq!(r(src, &[("messages", msgs)]), "<user>Q?user");
    }

    use super::*;

    fn msgs(pairs: &[(&str, &str)]) -> Value {
        let arr: Vec<serde_json::Value> = pairs.iter().map(|(r, c)| {
            serde_json::json!({"role": r, "content": c})
        }).collect();
        from_json(&serde_json::Value::Array(arr))
    }

    fn base_ctx(messages: Value, add_gen: bool) -> BTreeMap<String, Value> {
        let mut ctx = BTreeMap::new();
        ctx.insert("messages".into(), messages);
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_gen));
        ctx.insert("bos_token".into(), Value::Str("<s>".into()));
        ctx.insert("eos_token".into(), Value::Str("</s>".into()));
        ctx
    }

    #[test]
    fn test_chatml_simple() {
        let tpl = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let ctx = base_ctx(msgs(&[("system", "You are helpful."), ("user", "Hi")]), true);
        let out = render_template(tpl, ctx).unwrap();
        assert_eq!(out, "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn test_conditionals_and_concat() {
        let tpl = "{%- for m in messages -%}\n{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}\n{%- endfor -%}";
        let ctx = base_ctx(msgs(&[("user", "x")]), false);
        let out = render_template(tpl, ctx).unwrap();
        assert_eq!(out, "<|im_start|>user\nx<|im_end|>\n");
    }

    #[test]
    fn test_namespace_loop_mutation() {
        let tpl = "{%- set ns = namespace(found=false) -%}{%- for m in messages -%}{%- if m.role == 'assistant' -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}";
        let ctx = base_ctx(msgs(&[("user", "x"), ("assistant", "y")]), false);
        let out = render_template(tpl, ctx).unwrap();
        assert_eq!(out, "True");
    }

    #[test]
    fn test_loop_vars_and_filters() {
        let tpl = "{% for m in messages %}{{ loop.index }}:{{ m.content | upper }}{% if not loop.last %},{% endif %}{% endfor %}";
        let ctx = base_ctx(msgs(&[("user", "a"), ("user", "b")]), false);
        let out = render_template(tpl, ctx).unwrap();
        assert_eq!(out, "1:A,2:B");
    }

    #[test]
    fn test_default_filter_and_undefined() {
        let tpl = "{{ missing | default('fallback') }}-{{ present | default('x') }}";
        let mut ctx = BTreeMap::new();
        ctx.insert("present".into(), Value::Str("here".into()));
        let out = render_template(tpl, ctx).unwrap();
        assert_eq!(out, "fallback-here");
    }

    #[test]
    fn test_raise_exception() {
        let tpl = "{{ raise_exception('boom') }}";
        let err = render_template(tpl, BTreeMap::new()).unwrap_err();
        assert_eq!(err, "boom");
    }

    // The real Qwen2.5-Instruct chat template (no-tools path).
    const QWEN25: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\n' + message.content }}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"#;

    #[test]
    fn test_qwen25_real_template_with_system() {
        let ctx = base_ctx(msgs(&[("system", "You are a helpful assistant."), ("user", "Hello")]), true);
        let out = render_template(QWEN25, ctx).unwrap();
        let expected = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(out, expected);
    }

    #[test]
    fn test_qwen25_real_template_no_system() {
        let ctx = base_ctx(msgs(&[("user", "Hello")]), true);
        let out = render_template(QWEN25, ctx).unwrap();
        let expected = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(out, expected);
    }
}
