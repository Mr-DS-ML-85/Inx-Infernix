// ══════════════════════════════════════════════════════════════════════════════
// JSON PDA — incremental pushdown recognizer for constrained decoding
// ══════════════════════════════════════════════════════════════════════════════
//
// JSON is not a regular language: `{"a":{"b":{"c":1}}}` needs unbounded
// nesting, so a flat finite state machine cannot recognize it. This is a
// pushdown automaton — a byte-level state machine plus a stack of open
// containers.
//
// It is *incremental*: `accept_byte` consumes one byte and answers "is the
// input still a prefix of some valid JSON document?". That is exactly the
// question constrained decoding asks, because at every decode step we hold a
// partial document and need to know which continuations stay legal.
//
// Operating on bytes rather than `char` is deliberate. Multi-byte UTF-8 inside
// a string is simply "any byte >= 0x80", so byte-level needs no char-boundary
// handling and cannot split a codepoint across a token boundary.
//
// Grammar reference: RFC 8259.

/// An open container. One bit each — the stack is cheap to copy, which is what
/// makes the per-token mask test allocation-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Ctx {
    Obj,
    Arr,
}

/// Where inside a number we are. Numbers are the only JSON construct that is
/// not self-delimiting: `12` is complete but `12` followed by `3` is also
/// valid, so the number only ends when a delimiter arrives. Terminal-valid
/// states are `Zero`, `Int`, `Frac` and `ExpDigits` — the others are mid-token
/// and a document ending there is incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Num {
    /// Saw `-`, need a digit.
    Minus,
    /// Saw a leading `0`. JSON forbids `01`, so no digit may follow.
    Zero,
    /// In the integer part, at least one digit consumed.
    Int,
    /// Saw `.`, need a digit.
    Dot,
    /// In the fraction, at least one digit consumed.
    Frac,
    /// Saw `e`/`E`, need a sign or digit.
    Exp,
    /// Saw the exponent sign, need a digit.
    ExpSign,
    /// In the exponent, at least one digit consumed.
    ExpDigits,
}

impl Num {
    /// Can the number end here?
    fn is_terminal(self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::ExpDigits)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Mode {
    /// A value must start here.
    Val,
    /// A value must start here, or `]` may close an empty array.
    ValOrArrClose,
    /// A key string must start here (after `,` in an object).
    ObjKey,
    /// A key string must start here, or `}` may close an empty object.
    ObjKeyOrClose,
    /// Saw the key, need `:`.
    AfterKey,
    /// Inside a string body.
    Str,
    /// Saw `\` inside a string.
    StrEsc,
    /// Inside a `\uXXXX` escape; payload is how many hex digits remain.
    StrHex(u8),
    /// Inside a number.
    InNum(Num),
    /// Inside `true` / `false` / `null`; payload is (literal index, offset).
    Lit(u8, u8),
    /// A value just completed. Need `,` or a closing bracket.
    AfterVal,
    /// A complete top-level document. Only trailing whitespace may follow.
    Complete,
}

const LITERALS: [&[u8]; 3] = [b"true", b"false", b"null"];

/// Incremental JSON recognizer.
///
/// Answers "could this byte sequence still become valid JSON?" after every
/// byte. Once [`is_complete`](JsonPda::is_complete) is true the document is a
/// finished, well-formed JSON value.
#[derive(Debug, Clone)]
pub struct JsonPda {
    stack: Vec<Ctx>,
    mode: Mode,
    /// Whether the string currently being parsed is an object key. Keys and
    /// values share the string states; this says where to go when it closes.
    in_key: bool,
    /// What the top-level value is allowed to be. Nested values are always
    /// unrestricted — this only constrains the document root.
    root: Root,
}

/// Restriction on the type of the top-level value.
///
/// OpenAI's `response_format: {"type": "json_object"}` promises an *object*,
/// not any JSON value. Without this the model satisfies the constraint with
/// a bare `1.1`, which is well-formed JSON and useless.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Root {
    /// Any JSON value.
    Any,
    /// The document must be an object.
    Object,
    /// The document must be an array.
    Array,
}

/// Deepest nesting level [`JsonPda::state_key`] can encode. Beyond this the
/// packed stack would lose frames, so key generation refuses instead.
pub const MAX_KEYED_DEPTH: usize = 128;

/// A `Copy` fingerprint of a [`JsonPda`] state. See [`JsonPda::state_key`].
///
/// Fields are private: this is an opaque identity token, and equality is the
/// only operation that means anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateKey {
    mode: Mode,
    in_key: bool,
    root: Root,
    depth: u8,
    stack: u128,
}

impl Default for JsonPda {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonPda {
    /// Recognizer for any JSON value.
    pub fn new() -> Self {
        Self::with_root(Root::Any)
    }

    /// Recognizer that additionally pins the type of the top-level value.
    pub fn with_root(root: Root) -> Self {
        JsonPda { stack: Vec::new(), mode: Mode::Val, in_key: false, root }
    }

    pub fn reset(&mut self) {
        self.stack.clear();
        self.mode = Mode::Val;
        self.in_key = false;
    }

    /// Overwrite `self` with `other` without allocating. Used to reset the
    /// scratch recognizer once per vocabulary entry per decode step, where a
    /// `clone()` per token would mean ~150k allocations.
    pub fn copy_from(&mut self, other: &JsonPda) {
        self.stack.clear();
        self.stack.extend_from_slice(&other.stack);
        self.mode = other.mode;
        self.in_key = other.in_key;
        self.root = other.root;
    }

    /// A compact, `Copy` fingerprint of the entire recognizer state.
    ///
    /// `JsonPda` is exactly `(stack, mode, in_key, root)`, so this is a lossless
    /// encoding whenever the stack fits: the accepted-string set of two states
    /// with equal keys is identical, which is what lets a caller cache a token
    /// mask against it.
    ///
    /// The stack is packed one bit per frame (`Obj` = 0, `Arr` = 1). Documents
    /// nested deeper than [`MAX_KEYED_DEPTH`] return `None` so the caller falls
    /// back to recomputing rather than sharing a mask between distinct states.
    pub fn state_key(&self) -> Option<StateKey> {
        if self.stack.len() > MAX_KEYED_DEPTH {
            return None;
        }
        let mut bits = 0u128;
        for (i, ctx) in self.stack.iter().enumerate() {
            if matches!(ctx, Ctx::Arr) {
                bits |= 1u128 << i;
            }
        }
        Some(StateKey {
            mode: self.mode,
            in_key: self.in_key,
            root: self.root,
            depth: self.stack.len() as u8,
            stack: bits,
        })
    }

    /// A complete, well-formed top-level JSON value has been consumed.
    ///
    /// A bare top-level number is the awkward case: `0` is a finished document
    /// but the recognizer cannot know that until a delimiter arrives, and at
    /// end of input none ever does. So a terminal number state at depth zero
    /// counts as complete.
    pub fn is_complete(&self) -> bool {
        match self.mode {
            Mode::Complete => true,
            Mode::InNum(n) => n.is_terminal() && self.stack.is_empty(),
            _ => false,
        }
    }

    /// Feed a whole string. Returns false at the first byte that cannot
    /// continue a valid document; `self` is then in an unspecified state and
    /// must be discarded or reset.
    pub fn accept_str(&mut self, s: &str) -> bool {
        self.accept_bytes(s.as_bytes())
    }

    /// Feed raw bytes. The recognizer is byte-level throughout, so this is the
    /// primitive; [`accept_str`] is the convenience wrapper. Callers that hold
    /// the vocabulary as one flat buffer use this to avoid a `str` round-trip
    /// per token.
    ///
    /// [`accept_str`]: JsonPda::accept_str
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.accept_byte(b))
    }

    /// Feed one byte. Returns whether the input remains a valid JSON prefix.
    pub fn accept_byte(&mut self, b: u8) -> bool {
        // A number ends only when a delimiter arrives, and that delimiter is
        // itself meaningful (`,`, `}`, `]`). So closing the number re-dispatches
        // the same byte in the post-value state. One retry is always enough:
        // the second pass is never a number state.
        if let Mode::InNum(n) = self.mode {
            if is_num_byte(b) {
                return match self.step_num(n, b) {
                    Some(next) => {
                        self.mode = Mode::InNum(next);
                        true
                    }
                    None => false,
                };
            }
            // Delimiter: the number must be able to end here.
            if !n.is_terminal() {
                return false;
            }
            self.finish_value();
        }

        // Same story for bare literals, except they are self-delimiting: the
        // literal must be fully consumed before any delimiter is legal.
        if let Mode::Lit(idx, pos) = self.mode {
            let lit = LITERALS[idx as usize];
            if (pos as usize) < lit.len() {
                if lit[pos as usize] != b {
                    return false;
                }
                let pos = pos + 1;
                if pos as usize == lit.len() {
                    self.finish_value();
                } else {
                    self.mode = Mode::Lit(idx, pos);
                }
                return true;
            }
        }

        match self.mode {
            // ── string interior ────────────────────────────────────────────
            Mode::Str => match b {
                b'"' => {
                    if self.in_key {
                        self.in_key = false;
                        self.mode = Mode::AfterKey;
                    } else {
                        self.finish_value();
                    }
                    true
                }
                b'\\' => {
                    self.mode = Mode::StrEsc;
                    true
                }
                // RFC 8259: unescaped control characters are forbidden.
                0x00..=0x1F => false,
                _ => true,
            },
            Mode::StrEsc => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.mode = Mode::Str;
                    true
                }
                b'u' => {
                    self.mode = Mode::StrHex(4);
                    true
                }
                _ => false,
            },
            Mode::StrHex(n) => {
                if !b.is_ascii_hexdigit() {
                    return false;
                }
                self.mode = if n <= 1 { Mode::Str } else { Mode::StrHex(n - 1) };
                true
            }

            // ── structural positions ───────────────────────────────────────
            Mode::Val | Mode::ValOrArrClose => {
                if is_ws(b) {
                    return true;
                }
                if b == b']' && self.mode == Mode::ValOrArrClose {
                    return self.close(Ctx::Arr);
                }
                self.start_value(b)
            }

            Mode::ObjKey | Mode::ObjKeyOrClose => {
                if is_ws(b) {
                    return true;
                }
                if b == b'}' && self.mode == Mode::ObjKeyOrClose {
                    return self.close(Ctx::Obj);
                }
                if b == b'"' {
                    self.in_key = true;
                    self.mode = Mode::Str;
                    return true;
                }
                false
            }

            Mode::AfterKey => {
                if is_ws(b) {
                    return true;
                }
                if b == b':' {
                    self.mode = Mode::Val;
                    return true;
                }
                false
            }

            Mode::AfterVal => {
                if is_ws(b) {
                    return true;
                }
                match b {
                    b',' => match self.stack.last() {
                        // Trailing commas are invalid, so after `,` a value or
                        // key is mandatory — no closing bracket allowed.
                        Some(Ctx::Obj) => {
                            self.mode = Mode::ObjKey;
                            true
                        }
                        Some(Ctx::Arr) => {
                            self.mode = Mode::Val;
                            true
                        }
                        None => false,
                    },
                    b'}' => self.close(Ctx::Obj),
                    b']' => self.close(Ctx::Arr),
                    _ => false,
                }
            }

            Mode::Complete => is_ws(b),

            // Handled above, before the match.
            Mode::InNum(_) | Mode::Lit(_, _) => {
                // Reached only when a number was closed by a delimiter: the
                // re-dispatch below finishes the job.
                debug_assert!(false, "number/literal state must be resolved before dispatch");
                false
            }
        }
    }

    /// Begin a value with its first byte.
    fn start_value(&mut self, b: u8) -> bool {
        // An empty stack means this is the document root, which may be pinned
        // to a specific type. Nested values are never restricted.
        if self.stack.is_empty() {
            let ok = match self.root {
                Root::Any => true,
                Root::Object => b == b'{',
                Root::Array => b == b'[',
            };
            if !ok {
                return false;
            }
        }
        match b {
            b'{' => {
                self.stack.push(Ctx::Obj);
                self.mode = Mode::ObjKeyOrClose;
                true
            }
            b'[' => {
                self.stack.push(Ctx::Arr);
                self.mode = Mode::ValOrArrClose;
                true
            }
            b'"' => {
                self.in_key = false;
                self.mode = Mode::Str;
                true
            }
            b'-' => {
                self.mode = Mode::InNum(Num::Minus);
                true
            }
            b'0' => {
                self.mode = Mode::InNum(Num::Zero);
                true
            }
            b'1'..=b'9' => {
                self.mode = Mode::InNum(Num::Int);
                true
            }
            b't' => {
                self.mode = Mode::Lit(0, 1);
                true
            }
            b'f' => {
                self.mode = Mode::Lit(1, 1);
                true
            }
            b'n' => {
                self.mode = Mode::Lit(2, 1);
                true
            }
            _ => false,
        }
    }

    /// A value finished. Either the whole document is done or we are back
    /// inside the enclosing container.
    fn finish_value(&mut self) {
        self.mode = if self.stack.is_empty() { Mode::Complete } else { Mode::AfterVal };
    }

    /// Pop a container, checking it matches the bracket that closed it.
    fn close(&mut self, want: Ctx) -> bool {
        if self.stack.last() != Some(&want) {
            return false;
        }
        self.stack.pop();
        self.finish_value();
        true
    }

    fn step_num(&self, n: Num, b: u8) -> Option<Num> {
        let d = b.is_ascii_digit();
        match n {
            Num::Minus => match b {
                b'0' => Some(Num::Zero),
                b'1'..=b'9' => Some(Num::Int),
                _ => None,
            },
            // JSON forbids leading zeros: `0` may only be followed by `.` or an
            // exponent, never another digit.
            Num::Zero => match b {
                b'.' => Some(Num::Dot),
                b'e' | b'E' => Some(Num::Exp),
                _ => None,
            },
            Num::Int => match b {
                _ if d => Some(Num::Int),
                b'.' => Some(Num::Dot),
                b'e' | b'E' => Some(Num::Exp),
                _ => None,
            },
            Num::Dot => d.then_some(Num::Frac),
            Num::Frac => match b {
                _ if d => Some(Num::Frac),
                b'e' | b'E' => Some(Num::Exp),
                _ => None,
            },
            Num::Exp => match b {
                _ if d => Some(Num::ExpDigits),
                b'+' | b'-' => Some(Num::ExpSign),
                _ => None,
            },
            Num::ExpSign => d.then_some(Num::ExpDigits),
            Num::ExpDigits => d.then_some(Num::ExpDigits),
        }
    }
}

/// Bytes that can appear inside a number. Anything else delimits it.
fn is_num_byte(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(s: &str) -> bool {
        let mut p = JsonPda::new();
        p.accept_str(s) && p.is_complete()
    }

    /// Still a valid prefix, but not a finished document.
    fn is_prefix(s: &str) -> bool {
        let mut p = JsonPda::new();
        p.accept_str(s)
    }

    #[test]
    fn accepts_well_formed_documents() {
        for s in [
            "{}",
            "[]",
            "null",
            "true",
            "false",
            "0",
            "-0",
            "12",
            "-3.5",
            "1e10",
            "1E+10",
            "-2.5e-3",
            "\"\"",
            "\"hello\"",
            "\"a\\nb\"",
            "\"\\u00e9\"",
            "\"caf\u{e9}\"",
            "[1,2,3]",
            "{\"a\":1}",
            "{\"a\":1,\"b\":[true,null]}",
            "  { \"a\" : [ 1 , 2 ] }  ",
            // Deep nesting is the case a flat FSM cannot express.
            "{\"a\":{\"b\":{\"c\":{\"d\":[[[1]]]}}}}",
        ] {
            assert!(accepts(s), "should accept valid JSON: {s}");
        }
    }

    #[test]
    fn rejects_malformed_documents() {
        for s in [
            // The exact string the old flat-FSM grammar produced. It is a live
            // *prefix* (of `["]"]`) but not a finished document — see
            // `tracks_prefixes_incrementally`.
            "[\"]",
            "{",
            "[",
            "}",
            "]",
            "{]",
            "[}",
            "{\"a\"}",
            "{\"a\":}",
            "{\"a\":1,}",
            "[1,]",
            "[,1]",
            "01",
            "-",
            "1.",
            ".5",
            "1e",
            "1e+",
            "tru",
            "trux",
            "nul",
            "\"unterminated",
            "\"bad\\xescape\"",
            "\"\\u12\"",
            "{\"a\":1}}",
            "[1,2]]",
            "\"raw\ttab\"",
        ] {
            assert!(!accepts(s), "should reject invalid JSON: {s}");
        }
    }

    #[test]
    fn tracks_prefixes_incrementally() {
        // Valid prefixes that are not yet complete documents. `["]` is here on
        // purpose: it is what the old first-character mask emitted as a final
        // answer, and the fix is that the recognizer refuses to call it done
        // (so the grammar keeps EOS masked) — not that the token is illegal.
        for s in ["{", "[", "{\"a\"", "{\"a\":", "{\"a\":1", "-", "1.", "1e", "tru", "\"abc", "[\"]"] {
            assert!(is_prefix(s), "should be a live prefix: {s}");
            let mut p = JsonPda::new();
            assert!(p.accept_str(s));
            assert!(!p.is_complete(), "must not report complete mid-document: {s}");
        }

        // Prefixes that are already dead ends.
        for s in ["{}x", "01", "[,", "{,"] {
            assert!(!is_prefix(s), "should be rejected as a prefix: {s}");
        }
    }

    #[test]
    fn numbers_are_closed_by_their_delimiter() {
        // The delimiter that ends a number must still be processed as
        // structure, not swallowed.
        assert!(accepts("[1,2]"));
        assert!(accepts("{\"a\":1}"));
        assert!(accepts("[1 ,2]"));
        // A number that cannot legally end must reject its delimiter.
        assert!(!accepts("[1.,2]"));
        assert!(!accepts("{\"a\":-}"));
    }

    /// A bare top-level number has no closing delimiter, so completeness has
    /// to be judged from the number state itself. Getting this wrong means a
    /// `guided_json` request for `0` can never terminate: EOS stays masked
    /// because the document never reports itself finished.
    #[test]
    fn bare_top_level_numbers_report_complete() {
        for s in ["0", "-0", "42", "3.14", "1e5", "-2.5e-3"] {
            assert!(accepts(s), "bare number must be a complete document: {s}");
        }
        // Mid-number states are not complete.
        for s in ["-", "1.", "1e", "1e+"] {
            let mut p = JsonPda::new();
            assert!(p.accept_str(s), "{s} must still be a live prefix");
            assert!(!p.is_complete(), "{s} is mid-number, not a document");
        }
        // A number inside a container is not a complete document either.
        let mut p = JsonPda::new();
        assert!(p.accept_str("[1"));
        assert!(!p.is_complete(), "the array is still open");
    }

    #[test]
    fn copy_from_restores_state_without_allocating() {
        let mut base = JsonPda::new();
        assert!(base.accept_str("{\"a\":[1,"));

        let mut scratch = JsonPda::new();
        scratch.copy_from(&base);
        // Trial-advance down a path that fails.
        assert!(!scratch.accept_str("}"));

        // Restoring must give back the original state exactly, so the failed
        // trial cannot leak into the next one.
        scratch.copy_from(&base);
        assert!(scratch.accept_str("2]}"));
        assert!(scratch.is_complete());

        // And the source is untouched.
        assert!(!base.is_complete());
        assert!(base.accept_str("2]}"));
        assert!(base.is_complete());
    }

    #[test]
    fn complete_rejects_trailing_content() {
        let mut p = JsonPda::new();
        assert!(p.accept_str("{}"));
        assert!(p.is_complete());
        // Trailing whitespace is fine, a second document is not.
        assert!(p.accept_str("  \n"));
        assert!(p.is_complete());
        assert!(!p.accept_byte(b'{'));
    }
}
