//! Regular expressions and JSON Schema compiled to GBNF, so `guided_regex`,
//! `json_schema` / `guided_json` and `--json-schema` run on the GBNF engine
//! ([`crate::gbnf`]) with every constraint enforced, not only the root type.

use std::collections::HashMap;

use serde_json::Value;

/// `s` as a GBNF string literal.
pub fn lit(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() { esc_into(&mut o, c, false); }
    o.push('"');
    o
}

fn esc_into(o: &mut String, c: char, in_class: bool) {
    match c {
        '"' if !in_class => o.push_str("\\\""),
        '\\' => o.push_str("\\\\"),
        '\n' => o.push_str("\\n"),
        '\r' => o.push_str("\\r"),
        '\t' => o.push_str("\\t"),
        ']' | '[' | '-' | '^' if in_class => { o.push('\\'); o.push(c); }
        c if (c as u32) < 0x20 || c as u32 == 0x7F => o.push_str(&format!("\\x{:02X}", c as u32)),
        c => o.push(c),
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// REGEX → GBNF
// ══════════════════════════════════════════════════════════════════════════════

/// Characters a JSON string may hold unescaped.
const JSON_CHAR: &str = r#"[^"\\\x7F\x00-\x1F]"#;

struct Re<'a> {
    s: Vec<char>,
    i: usize,
    /// Inside a JSON string: `"` and `\` must come out escaped, and `.` and
    /// negated classes may not produce them or control characters raw.
    json: bool,
    _p: std::marker::PhantomData<&'a ()>,
}

impl Re<'_> {
    fn peek(&self) -> Option<char> { self.s.get(self.i).copied() }
    fn err<T>(&self, m: &str) -> Result<T, String> { Err(format!("regex error at {}: {m}", self.i)) }

    fn alts(&mut self) -> Result<String, String> {
        let mut alts = vec![self.seq()?];
        while self.peek() == Some('|') {
            self.i += 1;
            alts.push(self.seq()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { format!("({})", alts.join(" | ")) })
    }

    fn seq(&mut self) -> Result<String, String> {
        let mut parts: Vec<String> = Vec::new();
        while let Some(c) = self.peek() {
            let atom = match c {
                '|' | ')' => break,
                '^' if self.i == 0 => { self.i += 1; continue; }
                '$' if self.i + 1 == self.s.len() => { self.i += 1; continue; }
                '(' => {
                    self.i += 1;
                    if self.peek() == Some('?') {
                        self.i += 1;
                        match self.peek() {
                            Some(':') => self.i += 1,
                            Some('<') | Some('P') => {
                                while self.peek().is_some_and(|c| c != '>') { self.i += 1; }
                                self.i += 1;
                            }
                            _ => return self.err("lookaround and inline flags are not supported"),
                        }
                    }
                    let inner = self.alts()?;
                    if self.peek() != Some(')') { return self.err("expected ')'"); }
                    self.i += 1;
                    format!("({inner})")
                }
                '[' => self.class()?,
                '.' => { self.i += 1; if self.json { JSON_CHAR.to_string() } else { "[^\\n]".to_string() } }
                '\\' => { self.i += 1; self.escape()? }
                '*' | '+' | '?' | '{' => return self.err("quantifier without an operand"),
                c => { self.i += 1; self.char_lit(c) }
            };
            let atom = self.quant(atom)?;
            parts.push(atom);
        }
        Ok(if parts.is_empty() { "\"\"".into() } else { parts.join(" ") })
    }

    fn char_lit(&self, c: char) -> String {
        if self.json {
            match c {
                '"' => return lit("\\\""),
                '\\' => return lit("\\\\"),
                '\n' => return lit("\\n"),
                '\t' => return lit("\\t"),
                '\r' => return lit("\\r"),
                _ => {}
            }
        }
        lit(&c.to_string())
    }

    fn quant(&mut self, atom: String) -> Result<String, String> {
        let q = match self.peek() {
            Some('*') => { self.i += 1; "*".to_string() }
            Some('+') => { self.i += 1; "+".to_string() }
            Some('?') => { self.i += 1; "?".to_string() }
            Some('{') => {
                let st = self.i;
                while self.peek().is_some_and(|c| c != '}') { self.i += 1; }
                if self.peek().is_none() { return self.err("unterminated {m,n}"); }
                self.i += 1;
                self.s[st..self.i].iter().collect()
            }
            _ => return Ok(atom),
        };
        // Lazy / possessive suffixes change which match is found, not which
        // strings match.
        if matches!(self.peek(), Some('?') | Some('+')) { self.i += 1; }
        Ok(format!("{atom}{q}"))
    }

    /// Ranges of a `\d`-style class shorthand (positive form).
    fn shorthand(c: char) -> Option<(&'static [(char, char)], bool)> {
        const D: &[(char, char)] = &[('0', '9')];
        const W: &[(char, char)] = &[('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_')];
        const S: &[(char, char)] = &[(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r'), ('\x0B', '\x0C')];
        match c {
            'd' => Some((D, false)), 'D' => Some((D, true)),
            'w' => Some((W, false)), 'W' => Some((W, true)),
            's' => Some((S, false)), 'S' => Some((S, true)),
            _ => None,
        }
    }

    fn class_of(&self, ranges: &[(char, char)], neg: bool) -> String {
        let mut o = String::from("[");
        if neg { o.push('^'); }
        for &(a, b) in ranges {
            esc_into(&mut o, a, true);
            if a != b { o.push('-'); esc_into(&mut o, b, true); }
        }
        if neg && self.json { o.push_str("\"\\\\\\x7F\\x00-\\x1F"); }
        o.push(']');
        o
    }

    fn escaped_char(&mut self) -> Result<char, String> {
        let Some(e) = self.peek() else { return self.err("trailing '\\'") };
        self.i += 1;
        Ok(match e {
            'n' => '\n', 't' => '\t', 'r' => '\r', 'f' => '\x0C', 'v' => '\x0B', '0' => '\0',
            'x' | 'u' => {
                let n = if e == 'x' { 2 } else { 4 };
                let h: String = self.s.get(self.i..self.i + n).map(|v| v.iter().collect()).unwrap_or_default();
                let Ok(v) = u32::from_str_radix(&h, 16) else { return self.err("bad hex escape") };
                self.i += n;
                char::from_u32(v).unwrap_or('\u{FFFD}')
            }
            c => c,
        })
    }

    fn escape(&mut self) -> Result<String, String> {
        if let Some((r, neg)) = self.peek().and_then(Self::shorthand) {
            self.i += 1;
            return Ok(self.class_of(r, neg));
        }
        if matches!(self.peek(), Some('b') | Some('B')) { return self.err("word boundaries are not supported"); }
        let c = self.escaped_char()?;
        Ok(self.char_lit(c))
    }

    fn class(&mut self) -> Result<String, String> {
        self.i += 1;
        let neg = self.peek() == Some('^');
        if neg { self.i += 1; }
        let mut ranges: Vec<(char, char)> = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.peek() else { return self.err("unterminated character class") };
            if c == ']' && !first { self.i += 1; break; }
            first = false;
            self.i += 1;
            let a = if c == '\\' {
                if let Some((r, sneg)) = self.peek().and_then(Self::shorthand) {
                    if sneg { return self.err("negated shorthand inside a class is not supported"); }
                    self.i += 1;
                    ranges.extend_from_slice(r);
                    continue;
                }
                self.escaped_char()?
            } else { c };
            if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|&c| c != ']') {
                self.i += 1;
                let b = match self.peek() {
                    Some('\\') => { self.i += 1; self.escaped_char()? }
                    Some(b) => { self.i += 1; b }
                    None => return self.err("unterminated range"),
                };
                ranges.push((a, b));
            } else {
                ranges.push((a, a));
            }
        }
        if self.json && !neg {
            // A class that names `"`, `\` or a control character can only
            // appear escaped inside a JSON string.
            let special = |c: char| c == '"' || c == '\\' || (c as u32) < 0x20;
            if ranges.iter().any(|&(a, b)| (a..=b).any(special)) {
                let plain: Vec<(char, char)> = ranges.iter().copied().filter(|&(a, b)| !(a..=b).any(special)).collect();
                let mut alts = Vec::new();
                if !plain.is_empty() { alts.push(self.class_of(&plain, false)); }
                for &(a, b) in &ranges {
                    for c in (a..=b).filter(|&c| special(c)) { alts.push(self.char_lit(c)); }
                }
                return Ok(format!("({})", alts.join(" | ")));
            }
        }
        Ok(self.class_of(&ranges, neg))
    }
}

/// GBNF expression matching exactly the strings the regex matches in full.
pub fn regex_to_gbnf(pattern: &str, json: bool) -> Result<String, String> {
    let mut r = Re { s: pattern.chars().collect(), i: 0, json, _p: Default::default() };
    let e = r.alts()?;
    if r.i != r.s.len() { return r.err("unbalanced ')'"); }
    Ok(e)
}

/// A complete grammar for `guided_regex`.
pub fn regex_grammar(pattern: &str) -> Result<String, String> {
    Ok(format!("root ::= {}\n", regex_to_gbnf(pattern, false)?))
}

// ══════════════════════════════════════════════════════════════════════════════
// JSON SCHEMA → GBNF
// ══════════════════════════════════════════════════════════════════════════════

const PRIMITIVES: &str = r#"ws ::= | " " | "\n" [ \t]{0,20}
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
string ::= "\"" char* "\"" ws
integral-part ::= [0] | [1-9] [0-9]{0,15}
decimal-part ::= [0-9]{1,16}
number ::= "-"? integral-part ("." decimal-part)? ([eE] [-+]? integral-part)? ws
integer ::= "-"? integral-part ws
boolean ::= ("true" | "false") ws
null ::= "null" ws
value ::= object | array | string | number | boolean | null
object ::= "{" ws ( string ":" ws value ( "," ws string ":" ws value )* )? "}" ws
array ::= "[" ws ( value ( "," ws value )* )? "]" ws
"#;

struct Conv {
    root: Value,
    rules: Vec<(String, String)>,
    taken: HashMap<String, usize>,
    refs: HashMap<String, String>,
}

impl Conv {
    fn name(&mut self, base: &str) -> String {
        let mut b: String = base.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
        if b.is_empty() || !b.chars().next().unwrap().is_ascii_alphabetic() { b = format!("r-{b}"); }
        let n = self.taken.entry(b.clone()).or_insert(0);
        *n += 1;
        if *n == 1 { b } else { format!("{b}-{n}") }
    }

    fn rule(&mut self, base: &str, rhs: String) -> String {
        let n = self.name(base);
        self.rules.push((n.clone(), rhs));
        n
    }

    fn resolve(&self, r: &str) -> Result<Value, String> {
        let Some(path) = r.strip_prefix('#') else { return Err(format!("only local $ref is supported, got {r}")) };
        let mut v = &self.root;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            let part = part.replace("~1", "/").replace("~0", "~");
            v = v.get(&part).ok_or_else(|| format!("$ref {r} not found"))?;
        }
        Ok(v.clone())
    }

    fn json_lit(v: &Value) -> String { format!("{} ws", lit(&v.to_string())) }

    fn visit(&mut self, s: &Value, hint: &str) -> Result<String, String> {
        let o = match s {
            Value::Bool(true) => return Ok("value".into()),
            Value::Bool(false) => return Err("schema `false` matches nothing".into()),
            Value::Object(o) => o,
            _ => return Err("schema must be an object or a boolean".into()),
        };
        if let Some(r) = o.get("$ref").and_then(|r| r.as_str()) {
            if let Some(n) = self.refs.get(r) { return Ok(n.clone()); }
            let base = r.rsplit('/').next().unwrap_or("ref").to_string();
            let n = self.name(&base);
            self.refs.insert(r.to_string(), n.clone());
            let idx = self.rules.len();
            self.rules.push((n.clone(), String::new()));
            let target = self.resolve(r)?;
            let rhs = self.visit(&target, &base)?;
            self.rules[idx].1 = rhs;
            return Ok(n);
        }
        if let Some(c) = o.get("const") { return Ok(Self::json_lit(c)); }
        if let Some(Value::Array(e)) = o.get("enum") {
            if e.is_empty() { return Err("empty enum".into()); }
            return Ok(format!("({})", e.iter().map(Self::json_lit).collect::<Vec<_>>().join(" | ")));
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(Value::Array(alts)) = o.get(k) {
                let mut v = Vec::new();
                for (i, a) in alts.iter().enumerate() { v.push(self.visit(a, &format!("{hint}-{i}"))?); }
                return Ok(format!("({})", v.join(" | ")));
            }
        }
        if let Some(Value::Array(parts)) = o.get("allOf") {
            // Merge object parts: union of properties and of required keys.
            let mut props = serde_json::Map::new();
            let mut req: Vec<Value> = Vec::new();
            for p in parts {
                let p = match p.get("$ref").and_then(|r| r.as_str()) { Some(r) => self.resolve(r)?, None => p.clone() };
                if let Some(Value::Object(pp)) = p.get("properties") { for (k, v) in pp { props.insert(k.clone(), v.clone()); } }
                if let Some(Value::Array(r)) = p.get("required") { req.extend(r.iter().cloned()); }
            }
            let merged = serde_json::json!({
                "type": "object", "properties": props, "required": req, "additionalProperties": false
            });
            return self.visit(&merged, hint);
        }
        let ty = o.get("type");
        if let Some(Value::Array(ts)) = ty {
            let mut v = Vec::new();
            for t in ts {
                let mut sub = o.clone();
                sub.insert("type".into(), t.clone());
                v.push(self.visit(&Value::Object(sub), hint)?);
            }
            return Ok(format!("({})", v.join(" | ")));
        }
        let ty = ty.and_then(|t| t.as_str()).unwrap_or_else(|| {
            if o.contains_key("properties") || o.contains_key("additionalProperties") { "object" }
            else if o.contains_key("items") || o.contains_key("prefixItems") { "array" }
            else { "" }
        });
        match ty {
            "object" => self.object(o, hint),
            "array" => self.array(o, hint),
            "string" => self.string(o),
            "integer" => Ok("integer".into()),
            "number" => Ok("number".into()),
            "boolean" => Ok("boolean".into()),
            "null" => Ok("null".into()),
            _ => Ok("value".into()),
        }
    }

    fn object(&mut self, o: &serde_json::Map<String, Value>, hint: &str) -> Result<String, String> {
        let props: Vec<(&String, &Value)> = match o.get("properties") {
            Some(Value::Object(p)) => p.iter().collect(),
            _ => Vec::new(),
        };
        let required: Vec<&str> = match o.get("required") {
            Some(Value::Array(r)) => r.iter().filter_map(|v| v.as_str()).collect(),
            _ => Vec::new(),
        };
        // Extra keys: allowed when additionalProperties is true or a schema,
        // or when the object lists no properties at all.
        let extra: Option<String> = match o.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            Some(Value::Object(_)) => {
                let v = self.visit(&o["additionalProperties"], &format!("{hint}-value"))?;
                Some(self.rule(&format!("{hint}-extra-kv"), format!("string \":\" ws {v}")))
            }
            Some(Value::Bool(true)) => Some(self.rule(&format!("{hint}-extra-kv"), "string \":\" ws value".into())),
            _ if props.is_empty() => return Ok("object".into()),
            _ => None,
        };
        let mut req_kv = Vec::new();
        let mut opt_kv = Vec::new();
        for (k, v) in &props {
            let val = self.visit(v, &format!("{hint}-{k}"))?;
            let kv = self.rule(&format!("{hint}-{k}-kv"), format!("{} ws \":\" ws {val}", lit(&Value::String((*k).clone()).to_string())));
            if required.contains(&k.as_str()) { req_kv.push(kv) } else { opt_kv.push(kv) }
        }
        let body = if !req_kv.is_empty() {
            let mut b = req_kv.join(" \",\" ws ");
            for kv in &opt_kv { b.push_str(&format!(" ( \",\" ws {kv} )?")); }
            if let Some(e) = &extra { b.push_str(&format!(" ( \",\" ws {e} )*")); }
            b
        } else {
            // No required keys: any subset of the optional ones, in order.
            // R_i ::= kv_i ( "," ws R_{i+1} )? | R_{i+1}
            let mut items: Vec<String> = opt_kv.clone();
            if let Some(e) = &extra { items.push(self.rule(&format!("{hint}-extras"), format!("{e} ( \",\" ws {e} )*"))); }
            if items.is_empty() { return Ok("\"{\" ws \"}\" ws".into()); }
            let mut next: Option<String> = None;
            for kv in items.iter().rev() {
                let rhs = match &next {
                    None => kv.clone(),
                    Some(n) => format!("{kv} ( \",\" ws {n} )? | {n}"),
                };
                next = Some(self.rule(&format!("{hint}-rest"), rhs));
            }
            format!("( {} )?", next.unwrap())
        };
        Ok(format!("\"{{\" ws {body} \"}}\" ws"))
    }

    fn array(&mut self, o: &serde_json::Map<String, Value>, hint: &str) -> Result<String, String> {
        if let Some(Value::Array(pre)) = o.get("prefixItems") {
            let mut v = Vec::new();
            for (i, p) in pre.iter().enumerate() { v.push(self.visit(p, &format!("{hint}-{i}"))?); }
            return Ok(format!("\"[\" ws {} \"]\" ws", v.join(" \",\" ws ")));
        }
        let item = match o.get("items") {
            Some(i) => { let e = self.visit(i, &format!("{hint}-item"))?; self.rule(&format!("{hint}-item"), e) }
            None => "value".into(),
        };
        let min = o.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let max = o.get("maxItems").and_then(|v| v.as_u64()).map(|v| v as usize);
        if max == Some(0) { return Ok("\"[\" ws \"]\" ws".into()); }
        let rep = |lo: usize, hi: Option<usize>| match hi {
            Some(h) => format!("{{{lo},{h}}}"),
            None if lo == 0 => "*".to_string(),
            None => format!("{{{lo},}}"),
        };
        let body = if min == 0 {
            format!("( {item} ( \",\" ws {item} ){} )?", rep(0, max.map(|m| m - 1)))
        } else {
            format!("{item} ( \",\" ws {item} ){}", rep(min - 1, max.map(|m| m - 1)))
        };
        Ok(format!("\"[\" ws {body} \"]\" ws"))
    }

    fn string(&mut self, o: &serde_json::Map<String, Value>) -> Result<String, String> {
        if let Some(p) = o.get("pattern").and_then(|p| p.as_str()) {
            return Ok(format!("\"\\\"\" {} \"\\\"\" ws", regex_to_gbnf(p, true)?));
        }
        let fmt = match o.get("format").and_then(|f| f.as_str()) {
            Some("date") => Some(DATE.to_string()),
            Some("time") => Some(TIME.to_string()),
            Some("date-time") => Some(format!("{DATE} \"T\" {TIME}")),
            Some("uuid") => Some(r#"[0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12}"#.to_string()),
            _ => None,
        };
        if let Some(f) = fmt { return Ok(format!("\"\\\"\" {f} \"\\\"\" ws")); }
        let min = o.get("minLength").and_then(|v| v.as_u64());
        let max = o.get("maxLength").and_then(|v| v.as_u64());
        if min.is_some() || max.is_some() {
            let lo = min.unwrap_or(0);
            let r = match max { Some(h) => format!("{{{lo},{h}}}"), None => format!("{{{lo},}}") };
            return Ok(format!("\"\\\"\" char{r} \"\\\"\" ws"));
        }
        Ok("string".into())
    }
}

const DATE: &str = r#"[0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [12] [0-9] | "3" [01] )"#;
const TIME: &str = r#"( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{1,6} )? ( "Z" | [+-] ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] )?"#;

/// A complete GBNF grammar for a JSON Schema document.
pub fn schema_grammar(schema: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(schema).map_err(|e| format!("invalid JSON schema: {e}"))?;
    let mut c = Conv { root: v.clone(), rules: Vec::new(), taken: HashMap::new(), refs: HashMap::new() };
    for p in ["ws", "char", "string", "integral-part", "decimal-part", "number", "integer", "boolean", "null", "value", "object", "array", "root"] {
        c.taken.insert(p.into(), 1);
    }
    let root = c.visit(&v, "root")?;
    let mut g = format!("root ::= {root}\n");
    for (n, rhs) in &c.rules { g.push_str(&format!("{n} ::= {rhs}\n")); }
    g.push_str(PRIMITIVES);
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbnf::{Grammar, Matcher};

    fn ok(g: &str, s: &str) -> bool {
        let mut m = Matcher::new(Grammar::parse(g).unwrap_or_else(|e| panic!("{e}\n{g}")));
        m.accept_str(s) && m.is_complete()
    }

    #[test]
    fn regex_basics() {
        let g = regex_grammar(r"^\d{3}-[A-Z]+(x|yz)?\.$").unwrap();
        assert!(ok(&g, "123-AB."));
        assert!(ok(&g, "123-ABx."));
        assert!(ok(&g, "123-Ayz."));
        assert!(!ok(&g, "12-AB."));
        assert!(!ok(&g, "123-ab."));
        let g = regex_grammar(r"(?:a|b)*c\s\w+").unwrap();
        assert!(ok(&g, "ababc x_1"));
        assert!(!ok(&g, "abd x"));
        let g = regex_grammar(r"[^0-9]{2}").unwrap();
        assert!(ok(&g, "ab"));
        assert!(!ok(&g, "a1"));
    }

    #[test]
    fn schema_object_required_and_types() {
        let s = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
                    "tags":{"type":"array","items":{"type":"string"},"maxItems":2}},
                    "required":["name","age"]}"#;
        let g = schema_grammar(s).unwrap();
        assert!(ok(&g, r#"{"name": "a", "age": 3}"#));
        assert!(ok(&g, r#"{"name":"a","age":-3,"tags":["x","y"]}"#));
        assert!(!ok(&g, r#"{"name":"a"}"#));
        assert!(!ok(&g, r#"{"name":"a","age":"3"}"#));
        assert!(!ok(&g, r#"{"name":"a","age":3,"tags":["x","y","z"]}"#));
        assert!(!ok(&g, r#"{"name":"a","age":3,"other":1}"#));
    }

    #[test]
    fn schema_optional_only_enum_ref_pattern() {
        let s = r##"{"type":"object","properties":{
            "a":{"enum":["x","y"]},"b":{"$ref":"#/$defs/pt"},"c":{"type":"string","pattern":"^[a-c]{2}\"$"}},
            "$defs":{"pt":{"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}}}"##;
        let g = schema_grammar(s).unwrap();
        assert!(ok(&g, "{}"));
        assert!(ok(&g, r#"{"b":{"x":1.5}}"#));
        assert!(ok(&g, r#"{"a":"y","c":"ab\""}"#));
        assert!(!ok(&g, r#"{"a":"z"}"#));
        assert!(!ok(&g, r#"{"c":"ad\""}"#));
        assert!(!ok(&g, r#"{"b":{"x":1},"a":"x"}"#)); // declared order
    }

    #[test]
    fn schema_recursive_ref_and_any_of() {
        let s = r##"{"$ref":"#/$defs/node","$defs":{"node":{"type":"object",
            "properties":{"v":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v"]}}}"##;
        let g = schema_grammar(s).unwrap();
        assert!(ok(&g, r#"{"v":1,"kids":[{"v":null},{"v":2,"kids":[]}]}"#));
        assert!(!ok(&g, r#"{"v":1,"kids":[{"v":"s"}]}"#));
    }
}
