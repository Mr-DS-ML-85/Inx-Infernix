//! GBNF grammars (llama.cpp's grammar format) for constrained decoding.
//!
//! A grammar is parsed into rules made of alternatives, each a sequence of
//! elements: a character set or a reference to another rule. Repetition and
//! groups are rewritten into helper rules at parse time, so the recognizer
//! only ever sees those two element kinds.
//!
//! The recognizer is a pushdown automaton run as a set of stacks. Each stack
//! is a path through the grammar whose top points at the character set the
//! next character must match; an empty stack means the input so far is a
//! complete sentence. Accepting a character keeps the stacks whose top
//! matches it, advances them and re-expands any rule references now on top.
//!
//! Masking: stack sets are interned to ids and each (set, char) transition is
//! memoized, so the per-step mask is a walk over the vocabulary in sorted
//! order that shares work between tokens with a common prefix (a trie walk
//! without building the trie), and repeated states reuse a cached mask.
//!
//! Regular expressions and JSON Schema are compiled to GBNF text by
//! [`crate::json_schema`] and run on this same engine.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// One grammar element.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    /// Matches one character in (or, with `neg`, not in) the inclusive ranges.
    Chars { ranges: Vec<(u32, u32)>, neg: bool },
    /// Matches the rule with this id.
    Rule(u32),
}

impl Elem {
    fn matches(&self, c: u32) -> bool {
        match self {
            Elem::Chars { ranges, neg } => ranges.iter().any(|&(a, b)| a <= c && c <= b) != *neg,
            Elem::Rule(_) => false,
        }
    }
}

/// A parsed grammar: `rules[r][alt]` is the element sequence of one
/// alternative of rule `r`.
#[derive(Clone, Debug)]
pub struct Grammar {
    pub rules: Vec<Vec<Vec<Elem>>>,
    pub names: Vec<String>,
    pub root: u32,
}

// ══════════════════════════════════════════════════════════════════════════════
// PARSER
// ══════════════════════════════════════════════════════════════════════════════

struct Parser {
    s: Vec<char>,
    i: usize,
    ids: HashMap<String, u32>,
    names: Vec<String>,
    rules: Vec<Option<Vec<Vec<Elem>>>>,
}

fn is_name_char(c: char) -> bool { c.is_ascii_alphanumeric() || c == '-' || c == '_' }

impl Parser {
    fn peek(&self) -> Option<char> { self.s.get(self.i).copied() }
    fn peek_at(&self, k: usize) -> Option<char> { self.s.get(self.i + k).copied() }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        let line = self.s[..self.i.min(self.s.len())].iter().filter(|&&c| c == '\n').count() + 1;
        Err(format!("grammar parse error at line {line}: {msg}"))
    }

    /// Skip spaces and comments; newlines too when `nl`.
    fn skip(&mut self, nl: bool) {
        while let Some(c) = self.peek() {
            if c == ' ' || c == '\t' || (nl && (c == '\n' || c == '\r')) {
                self.i += 1;
            } else if c == '#' {
                while self.peek().is_some_and(|c| c != '\n') { self.i += 1; }
            } else {
                break;
            }
        }
    }

    fn id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.ids.get(name) { return id; }
        let id = self.rules.len() as u32;
        self.ids.insert(name.to_string(), id);
        self.names.push(name.to_string());
        self.rules.push(None);
        id
    }

    /// A new helper rule named after `base`.
    fn fresh(&mut self, base: u32, alts: Vec<Vec<Elem>>) -> u32 {
        let id = self.rules.len() as u32;
        self.names.push(format!("{}-{}", self.names[base as usize], id));
        self.rules.push(Some(alts));
        id
    }

    fn name(&mut self) -> Result<String, String> {
        let st = self.i;
        while self.peek().is_some_and(is_name_char) { self.i += 1; }
        if self.i == st { return self.err("expected a rule name"); }
        Ok(self.s[st..self.i].iter().collect())
    }

    fn hex(&mut self, n: usize) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..n {
            let Some(d) = self.peek().and_then(|c| c.to_digit(16)) else { return self.err("bad hex escape") };
            v = v * 16 + d;
            self.i += 1;
        }
        Ok(v)
    }

    /// One (possibly escaped) character inside a literal or a class.
    fn char_lit(&mut self) -> Result<u32, String> {
        let Some(c) = self.peek() else { return self.err("unexpected end of grammar") };
        self.i += 1;
        if c != '\\' { return Ok(c as u32); }
        let Some(e) = self.peek() else { return self.err("unexpected end after '\\'") };
        self.i += 1;
        Ok(match e {
            'n' => '\n' as u32, 'r' => '\r' as u32, 't' => '\t' as u32, '0' => 0,
            'x' => self.hex(2)?, 'u' => self.hex(4)?, 'U' => self.hex(8)?,
            other => other as u32,
        })
    }

    fn rule(&mut self) -> Result<(), String> {
        let name = self.name()?;
        self.skip(false);
        if !(self.peek() == Some(':') && self.peek_at(1) == Some(':') && self.peek_at(2) == Some('=')) {
            return self.err(&format!("expected '::=' after '{name}'"));
        }
        self.i += 3;
        self.skip(true);
        let id = self.id(&name);
        if self.rules[id as usize].is_some() { return self.err(&format!("rule '{name}' defined twice")); }
        let alts = self.alts(id, false)?;
        self.rules[id as usize] = Some(alts);
        Ok(())
    }

    fn alts(&mut self, owner: u32, nested: bool) -> Result<Vec<Vec<Elem>>, String> {
        let mut alts = vec![self.seq(owner, nested)?];
        loop {
            let save = self.i;
            self.skip(true);
            if self.peek() == Some('|') {
                self.i += 1;
                self.skip(true);
                alts.push(self.seq(owner, nested)?);
            } else {
                self.i = save;
                return Ok(alts);
            }
        }
    }

    fn seq(&mut self, owner: u32, nested: bool) -> Result<Vec<Elem>, String> {
        let mut seq = Vec::new();
        loop {
            self.skip(nested);
            let Some(c) = self.peek() else { break };
            let atom: Vec<Elem> = match c {
                '|' | ')' | '\n' | '\r' => break,
                '"' => {
                    self.i += 1;
                    let mut v = Vec::new();
                    while self.peek() != Some('"') {
                        if self.peek().is_none() { return self.err("unterminated string literal"); }
                        let ch = self.char_lit()?;
                        v.push(Elem::Chars { ranges: vec![(ch, ch)], neg: false });
                    }
                    self.i += 1;
                    if v.is_empty() { continue; }
                    v
                }
                '[' => {
                    self.i += 1;
                    let neg = self.peek() == Some('^');
                    if neg { self.i += 1; }
                    let mut ranges = Vec::new();
                    while self.peek() != Some(']') {
                        if self.peek().is_none() { return self.err("unterminated character class"); }
                        let a = self.char_lit()?;
                        if self.peek() == Some('-') && self.peek_at(1).is_some_and(|c| c != ']') {
                            self.i += 1;
                            let b = self.char_lit()?;
                            ranges.push((a.min(b), a.max(b)));
                        } else {
                            ranges.push((a, a));
                        }
                    }
                    self.i += 1;
                    vec![Elem::Chars { ranges, neg }]
                }
                '.' => { self.i += 1; vec![Elem::Chars { ranges: Vec::new(), neg: true }] }
                '(' => {
                    self.i += 1;
                    self.skip(true);
                    let alts = self.alts(owner, true)?;
                    self.skip(true);
                    if self.peek() != Some(')') { return self.err("expected ')'"); }
                    self.i += 1;
                    vec![Elem::Rule(self.fresh(owner, alts))]
                }
                c if is_name_char(c) => { let n = self.name()?; vec![Elem::Rule(self.id(&n))] }
                c => return self.err(&format!("unexpected character '{c}'")),
            };
            self.skip(false);
            let rep = match self.peek() {
                Some('*') => { self.i += 1; Some((0, None)) }
                Some('+') => { self.i += 1; Some((1, None)) }
                Some('?') => { self.i += 1; Some((0, Some(1))) }
                Some('{') => {
                    self.i += 1;
                    self.skip(false);
                    let num = |p: &mut Parser| -> Option<usize> {
                        let st = p.i;
                        while p.peek().is_some_and(|c| c.is_ascii_digit()) { p.i += 1; }
                        (p.i > st).then(|| p.s[st..p.i].iter().collect::<String>().parse().ok()).flatten()
                    };
                    let min = num(self).unwrap_or(0);
                    self.skip(false);
                    let max = if self.peek() == Some(',') {
                        self.i += 1;
                        self.skip(false);
                        num(self)
                    } else {
                        Some(min)
                    };
                    self.skip(false);
                    if self.peek() != Some('}') { return self.err("expected '}' in repetition"); }
                    self.i += 1;
                    if max.is_some_and(|m| m < min) { return self.err("repetition max below min"); }
                    Some((min, max))
                }
                _ => None,
            };
            match rep {
                Some((min, max)) => seq.extend(self.repeat(owner, atom, min, max)),
                None => seq.extend(atom),
            }
        }
        Ok(seq)
    }

    /// `atom{min,max}` as plain elements plus helper rules.
    fn repeat(&mut self, owner: u32, atom: Vec<Elem>, min: usize, max: Option<usize>) -> Vec<Elem> {
        let mut out = Vec::with_capacity(atom.len() * min + 1);
        for _ in 0..min { out.extend(atom.iter().cloned()); }
        match max {
            None => {
                // R ::= atom R | ε   (right recursion in tail position keeps
                // the stack flat however many times it repeats)
                let r = self.fresh(owner, Vec::new());
                let mut a = atom;
                a.push(Elem::Rule(r));
                self.rules[r as usize] = Some(vec![a, Vec::new()]);
                out.push(Elem::Rule(r));
            }
            Some(max) if max > min => {
                // R_k ::= atom R_{k+1} | ε, nested max-min deep.
                let mut tail: Option<u32> = None;
                for _ in 0..max - min {
                    let mut a = atom.clone();
                    if let Some(t) = tail { a.push(Elem::Rule(t)); }
                    tail = Some(self.fresh(owner, vec![a, Vec::new()]));
                }
                out.push(Elem::Rule(tail.unwrap()));
            }
            Some(_) => {}
        }
        out
    }
}

impl Grammar {
    /// Parse GBNF source. The start rule is `root`.
    pub fn parse(src: &str) -> Result<Grammar, String> {
        let mut p = Parser { s: src.chars().collect(), i: 0, ids: HashMap::new(), names: Vec::new(), rules: Vec::new() };
        loop {
            p.skip(true);
            if p.peek().is_none() { break; }
            p.rule()?;
        }
        let Some(&root) = p.ids.get("root") else { return Err("grammar has no 'root' rule".into()) };
        let mut rules = Vec::with_capacity(p.rules.len());
        for (i, r) in p.rules.into_iter().enumerate() {
            match r {
                Some(r) => rules.push(r),
                None => return Err(format!("grammar references undefined rule '{}'", p.names[i])),
            }
        }
        let g = Grammar { rules, names: p.names, root };
        g.check_left_recursion()?;
        Ok(g)
    }

    /// The recognizer expands rule references depth-first, so a rule that can
    /// reach itself without consuming a character would loop forever.
    fn check_left_recursion(&self) -> Result<(), String> {
        let n = self.rules.len();
        // Nullable rules, to a fixed point.
        let mut nullable = vec![false; n];
        loop {
            let mut changed = false;
            for r in 0..n {
                if nullable[r] { continue; }
                if self.rules[r].iter().any(|alt| alt.iter().all(|e| matches!(e, Elem::Rule(c) if nullable[*c as usize]))) {
                    nullable[r] = true;
                    changed = true;
                }
            }
            if !changed { break; }
        }
        // Rules each rule can start with.
        let first: Vec<Vec<u32>> = (0..n).map(|r| {
            let mut v = Vec::new();
            for alt in &self.rules[r] {
                for e in alt {
                    match e {
                        Elem::Rule(c) => { v.push(*c); if !nullable[*c as usize] { break; } }
                        Elem::Chars { .. } => break,
                    }
                }
            }
            v
        }).collect();
        // A cycle in the "can start with" graph is left recursion.
        let mut state = vec![0u8; n]; // 0 new, 1 on stack, 2 done
        fn dfs(r: usize, first: &[Vec<u32>], st: &mut [u8], names: &[String]) -> Result<(), String> {
            st[r] = 1;
            for &c in &first[r] {
                match st[c as usize] {
                    1 => return Err(format!("grammar is left-recursive through rule '{}'", names[c as usize])),
                    0 => dfs(c as usize, first, st, names)?,
                    _ => {}
                }
            }
            st[r] = 2;
            Ok(())
        }
        for r in 0..n {
            if state[r] == 0 { dfs(r, &first, &mut state, &self.names)?; }
        }
        Ok(())
    }

    // ── recognizer ────────────────────────────────────────────────────────────

    fn elem(&self, p: Pos) -> &Elem { &self.rules[p[0] as usize][p[1] as usize][p[2] as usize] }

    fn seq_len(&self, p: Pos) -> usize { self.rules[p[0] as usize][p[1] as usize].len() }

    /// Push the stacks `stack` stands for with a character set (or nothing)
    /// on top. Every position on a stack points at an element that exists.
    fn expand(&self, mut stack: Stack, out: &mut Vec<Stack>) {
        let Some(&top) = stack.last() else { out.push(stack); return };
        match self.elem(top) {
            Elem::Chars { .. } => out.push(stack),
            Elem::Rule(c) => {
                stack.pop();
                // The continuation after the reference; dropped when there is
                // none, so tail references do not grow the stack.
                if (top[2] as usize) + 1 < self.seq_len(top) { stack.push([top[0], top[1], top[2] + 1]); }
                let alts = &self.rules[*c as usize];
                for (ai, alt) in alts.iter().enumerate() {
                    let mut s = if ai + 1 == alts.len() { std::mem::take(&mut stack) } else { stack.clone() };
                    if !alt.is_empty() { s.push([*c, ai as u32, 0]); }
                    self.expand(s, out);
                }
            }
        }
    }

    fn start_stacks(&self) -> Vec<Stack> {
        let mut out = Vec::new();
        for (ai, alt) in self.rules[self.root as usize].iter().enumerate() {
            let s = if alt.is_empty() { Vec::new() } else { vec![[self.root, ai as u32, 0]] };
            self.expand(s, &mut out);
        }
        out.sort();
        out.dedup();
        out
    }

    fn advance(&self, stacks: &[Stack], c: u32) -> Vec<Stack> {
        let mut out = Vec::new();
        for s in stacks {
            let Some(&top) = s.last() else { continue };
            if !self.elem(top).matches(c) { continue; }
            let mut n = s.clone();
            n.pop();
            if (top[2] as usize) + 1 < self.seq_len(top) { n.push([top[0], top[1], top[2] + 1]); }
            self.expand(n, &mut out);
        }
        out.sort();
        out.dedup();
        out
    }
}

/// Rule, alternative, element index.
type Pos = [u32; 3];
type Stack = Vec<Pos>;

// ══════════════════════════════════════════════════════════════════════════════
// MATCHER (interned stack sets, memoized transitions)
// ══════════════════════════════════════════════════════════════════════════════

/// Set id of the empty stack set: no continuation, the input is rejected.
const DEAD: u32 = 0;
/// Interned sets past this many are dropped (all but the current one).
const MAX_SETS: usize = 1 << 16;

pub struct Matcher {
    g: Grammar,
    sets: Vec<Vec<Stack>>,
    ids: HashMap<Vec<Stack>, u32>,
    trans: HashMap<(u32, u32), u32>,
    start: Vec<Stack>,
    cur: u32,
}

impl Matcher {
    pub fn new(g: Grammar) -> Matcher {
        let start = g.start_stacks();
        let mut m = Matcher { g, sets: vec![Vec::new()], ids: HashMap::new(), trans: HashMap::new(), start, cur: DEAD };
        m.cur = m.intern(m.start.clone());
        m
    }

    fn intern(&mut self, s: Vec<Stack>) -> u32 {
        if s.is_empty() { return DEAD; }
        if let Some(&id) = self.ids.get(&s) { return id; }
        let id = self.sets.len() as u32;
        self.ids.insert(s.clone(), id);
        self.sets.push(s);
        id
    }

    fn step(&mut self, set: u32, c: u32) -> u32 {
        if set == DEAD { return DEAD; }
        if let Some(&n) = self.trans.get(&(set, c)) { return n; }
        let next = self.g.advance(&self.sets[set as usize], c);
        let n = self.intern(next);
        self.trans.insert((set, c), n);
        n
    }

    fn complete_set(&self, set: u32) -> bool { self.sets[set as usize].iter().any(|s| s.is_empty()) }

    /// Is the input so far a complete sentence of the grammar?
    pub fn is_complete(&self) -> bool { self.complete_set(self.cur) }

    /// Feed `text`; false (state unchanged) if the grammar rejects it.
    pub fn accept_str(&mut self, text: &str) -> bool {
        let mut s = self.cur;
        for ch in text.chars() {
            s = self.step(s, ch as u32);
            if s == DEAD { return false; }
        }
        self.cur = s;
        true
    }

    pub fn reset(&mut self) {
        self.cur = self.intern(self.start.clone());
    }

    /// Drop the interned sets and transitions, keeping the current state.
    /// Returns true when it did (cached masks keyed by set id are stale).
    fn maybe_gc(&mut self) -> bool {
        if self.sets.len() < MAX_SETS { return false; }
        let cur = std::mem::take(&mut self.sets[self.cur as usize]);
        self.sets = vec![Vec::new()];
        self.ids.clear();
        self.trans.clear();
        self.cur = self.intern(cur);
        true
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// SORTED VOCABULARY (shared per tokenizer)
// ══════════════════════════════════════════════════════════════════════════════

/// The vocabulary sorted by text, with each entry's common prefix length with
/// the previous entry, so a mask walk can reuse the states of that prefix.
pub struct SortedVocab {
    /// (token id, start, len, lcp) into `chars`, sorted by text.
    entries: Vec<(u32, u32, u32, u32)>,
    chars: Vec<u32>,
    /// Text-less (control) token ids.
    control: Vec<u32>,
    /// Bitset width in u64 words.
    words: usize,
}

impl SortedVocab {
    fn build(vocab: &HashMap<u32, String>) -> SortedVocab {
        let max_id = vocab.keys().copied().max().unwrap_or(0) as usize;
        let mut items: Vec<(Vec<u32>, u32)> = Vec::with_capacity(vocab.len());
        let mut control = Vec::new();
        for (&id, s) in vocab {
            if s.is_empty() { control.push(id); continue; }
            // A token that decodes to U+FFFD is a partial UTF-8 byte sequence;
            // the grammar works on characters, so it is never offered.
            if s.contains('\u{FFFD}') { continue; }
            items.push((s.chars().map(|c| c as u32).collect(), id));
        }
        items.sort_unstable();
        let mut entries = Vec::with_capacity(items.len());
        let mut chars = Vec::with_capacity(items.iter().map(|i| i.0.len()).sum());
        let mut prev: &[u32] = &[];
        for (text, id) in &items {
            let lcp = prev.iter().zip(text.iter()).take_while(|(a, b)| a == b).count();
            entries.push((*id, chars.len() as u32, text.len() as u32, lcp as u32));
            chars.extend_from_slice(text);
            prev = text;
        }
        control.sort_unstable();
        SortedVocab { entries, chars, control, words: max_id / 64 + 1 }
    }

    /// The sorted form of `vocab`, built once per tokenizer map.
    pub fn of(vocab: &HashMap<u32, String>) -> Arc<SortedVocab> {
        static CACHE: OnceLock<Mutex<HashMap<(usize, usize), Arc<SortedVocab>>>> = OnceLock::new();
        let key = (vocab as *const _ as usize, vocab.len());
        let cache = CACHE.get_or_init(Default::default);
        if let Some(v) = cache.lock().unwrap().get(&key) { return v.clone(); }
        let v = Arc::new(SortedVocab::build(vocab));
        cache.lock().unwrap().insert(key, v.clone());
        v
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// BACKEND
// ══════════════════════════════════════════════════════════════════════════════

/// Cached masks per request; each is `vocab/8` bytes (~19 KB at 152k).
const MAX_CACHED_MASKS: usize = 256;

/// GBNF-constrained decoding.
pub struct GbnfGrammar<'v> {
    m: Matcher,
    sv: Arc<SortedVocab>,
    vocab: &'v HashMap<u32, String>,
    cache: HashMap<u32, Box<[u64]>>,
    /// Scratch: stack-set id after each prefix length of the current token.
    states: Vec<u32>,
}

impl<'v> GbnfGrammar<'v> {
    pub fn new(src: &str, vocab: &'v HashMap<u32, String>) -> Result<Self, String> {
        let g = Grammar::parse(src)?;
        Ok(GbnfGrammar { m: Matcher::new(g), sv: SortedVocab::of(vocab), vocab, cache: HashMap::new(), states: Vec::new() })
    }

    fn build_mask(&mut self) -> Box<[u64]> {
        let sv = self.sv.clone();
        let mut bits = vec![0u64; sv.words].into_boxed_slice();
        let mut n_valid = 0usize;
        let set = |bits: &mut [u64], id: u32| bits[id as usize / 64] |= 1u64 << (id % 64);
        if self.m.is_complete() {
            for &id in &sv.control { set(&mut bits, id); n_valid += 1; }
        }
        let states = &mut self.states;
        states.clear();
        states.push(self.m.cur);
        for &(id, start, len, lcp) in &sv.entries {
            states.truncate(lcp as usize + 1);
            let mut s = *states.last().unwrap();
            while s != DEAD && states.len() <= len as usize {
                let c = sv.chars[start as usize + states.len() - 1];
                s = self.m.step(s, c);
                states.push(s);
            }
            if s != DEAD && states.len() == len as usize + 1 {
                set(&mut bits, id);
                n_valid += 1;
            }
        }
        if n_valid == 0 {
            // Dead end: let generation stop rather than pick from all -inf.
            for &id in &sv.control { set(&mut bits, id); }
        }
        bits
    }

    /// Make sure the mask for the current state is cached; returns its key.
    fn mask_key(&mut self) -> u32 {
        if self.m.maybe_gc() { self.cache.clear(); }
        let k = self.m.cur;
        if !self.cache.contains_key(&k) {
            if self.cache.len() >= MAX_CACHED_MASKS { self.cache.clear(); }
            let b = self.build_mask();
            self.cache.insert(k, b);
        }
        k
    }
}

impl crate::grammar::GrammarBackend for GbnfGrammar<'_> {
    fn apply_constraint(&mut self, logits: &mut [f32], _tokens: &[u32], _vocab_size: usize) {
        let k = self.mask_key();
        crate::grammar::apply_mask(logits, &self.cache[&k]);
    }

    fn reset(&mut self) { self.m.reset(); }

    fn is_accepting(&self) -> bool { self.m.is_complete() }

    fn valid_token_count(&self, _vocab_size: usize) -> usize {
        let mut m = Matcher::new(self.m.g.clone());
        m.sets = self.m.sets.clone();
        m.ids = self.m.ids.clone();
        m.cur = self.m.cur;
        self.vocab.values().filter(|t| {
            if t.is_empty() { return m.is_complete(); }
            let save = m.cur;
            let ok = m.accept_str(t);
            m.cur = save;
            ok
        }).count()
    }

    fn accept_token(&mut self, token_str: &str) -> bool {
        token_str.is_empty() || self.m.accept_str(token_str)
    }

    fn accept_token_id(&mut self, token_id: u32) -> bool {
        match self.vocab.get(&token_id) {
            Some(t) if !t.is_empty() => self.m.accept_str(t),
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::GrammarBackend;

    fn accepts(src: &str, text: &str) -> bool {
        let mut m = Matcher::new(Grammar::parse(src).unwrap());
        m.accept_str(text) && m.is_complete()
    }

    #[test]
    fn parses_and_recognizes() {
        let g = r#"
            root ::= greeting " " name ("!" | "?")?   # trailing punctuation
            greeting ::= "hi" | "hello"
            name ::= [A-Z] [a-z]*
        "#;
        assert!(accepts(g, "hi Bob"));
        assert!(accepts(g, "hello Al!"));
        assert!(!accepts(g, "hey Bob"));
        assert!(!accepts(g, "hi bob"));
        assert!(!accepts(g, "hi Bob!!"));
    }

    #[test]
    fn repetition_bounds_and_escapes() {
        let g = r#"root ::= [0-9]{2,3} "\n" [^\x00-\x1F"]+ "\x41""#;
        assert!(accepts(g, "12\nok A"));
        assert!(accepts(g, "123\nzA"));
        assert!(!accepts(g, "1\nzA"));
        assert!(!accepts(g, "1234\nzA"));
        assert!(!accepts(g, "12\n\"A"));
    }

    #[test]
    fn multi_line_alternatives_and_nesting() {
        let g = "root ::= list\nlist ::= \"[\" (item (\",\" item)*)? \"]\"\n  | \"none\"\nitem ::= list | [a-z]+\n";
        assert!(accepts(g, "[a,[b,c],[]]"));
        assert!(accepts(g, "none"));
        assert!(!accepts(g, "[a,]"));
        assert!(!accepts(g, "[[a]"));
    }

    #[test]
    fn rejects_bad_grammars() {
        assert!(Grammar::parse("start ::= \"a\"").is_err());
        assert!(Grammar::parse("root ::= foo").is_err());
        assert!(Grammar::parse("root ::= root \"a\" | \"b\"").is_err());
    }

    #[test]
    fn mask_matches_direct_simulation() {
        let words = ["{", "}", "a", "ab", "abc", "b", "\"", "\"a", "x", "", "ba", "aa"];
        let vocab: HashMap<u32, String> = words.iter().enumerate().map(|(i, s)| (i as u32, s.to_string())).collect();
        let src = r#"root ::= "{" [ab]+ "}""#;
        let mut g = GbnfGrammar::new(src, &vocab).unwrap();
        for step in ["{", "ab", "a", "}"] {
            let mut logits = vec![0f32; words.len()];
            g.apply_constraint(&mut logits, &[], words.len());
            for (i, w) in words.iter().enumerate() {
                let mut m = Matcher::new(Grammar::parse(src).unwrap());
                m.cur = m.intern(g.m.sets[g.m.cur as usize].clone());
                let want = if w.is_empty() { g.m.is_complete() } else { m.accept_str(w) };
                assert_eq!(logits[i].is_finite(), want, "step {step:?} token {w:?}");
            }
            assert!(g.accept_token(step));
        }
        assert!(g.is_accepting());
    }
}
