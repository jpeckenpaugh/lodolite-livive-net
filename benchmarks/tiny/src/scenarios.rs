//! Minimal deterministic parser for the existing `scenarios.json` format.
//!
//! The benchmark never copies the scenario file into this repository. This
//! parser supports the JSON subset needed to read the existing file without an
//! external dependency: objects, arrays, strings (including `\uXXXX` escapes),
//! numbers, booleans, and null. Unknown object fields are ignored.

use std::fmt;

/// One evaluation scenario.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    pub id: String,
    pub question: String,
    pub expected: Vec<String>,
    pub category: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(fields) => fields
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct ParseError {
    message: String,
    offset: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.offset)
    }
}

impl std::error::Error for ParseError {}

/// Read and parse `scenarios.json`-shaped data from `path`.
pub fn parse_file(path: &str) -> Result<Vec<Scenario>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read scenarios {path}: {e}"))?;
    parse_str(&text).map_err(|e| format!("failed to parse scenarios {path}: {e}"))
}

/// Parse `scenarios.json`-shaped text.
pub fn parse_str(text: &str) -> Result<Vec<Scenario>, String> {
    let mut parser = Parser::new(text);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser
            .error("trailing data after JSON document")
            .to_string());
    }
    let scenarios = root
        .get("scenarios")
        .ok_or_else(|| "scenario file has no `scenarios` array".to_string())?;
    let entries = match scenarios {
        Json::Array(entries) => entries,
        _ => return Err("`scenarios` is not an array".to_string()),
    };
    if entries.is_empty() {
        return Err("`scenarios` array is empty".to_string());
    }
    let mut out = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        out.push(parse_scenario(entry).map_err(|e| format!("scenario {index}: {e}"))?);
    }
    Ok(out)
}

fn parse_scenario(value: &Json) -> Result<Scenario, String> {
    if !matches!(value, Json::Object(_)) {
        return Err("entry is not an object".to_string());
    }
    let id = required_string(value, "id")?;
    let question = required_string(value, "question")?;
    let expected_value = value
        .get("expected")
        .ok_or_else(|| "missing required field `expected`".to_string())?;
    let expected = match expected_value {
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    Json::String(s) => out.push(s.clone()),
                    _ => return Err(format!("`expected` item {i} is not a string")),
                }
            }
            out
        }
        _ => return Err("`expected` is not an array".to_string()),
    };
    if expected.is_empty() {
        return Err("`expected` is empty".to_string());
    }
    let category = match value.get("category") {
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err("`category` is not a string".to_string()),
        None => None,
    };
    Ok(Scenario {
        id,
        question,
        expected,
        category,
    })
}

fn required_string(value: &Json, key: &str) -> Result<String, String> {
    match value.get(key) {
        Some(Json::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(Json::String(_)) => Err(format!("required field `{key}` is empty")),
        Some(_) => Err(format!("required field `{key}` is not a string")),
        None => Err(format!("missing required field `{key}`")),
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn error(&self, message: &str) -> ParseError {
        ParseError {
            message: message.to_string(),
            offset: self.pos,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(Json::String),
            Some(b't') => self.parse_literal(b"true", Json::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Json::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(self.error("unexpected character").to_string()),
            None => Err(self.error("unexpected end of input").to_string()),
        }
    }

    fn parse_literal(&mut self, literal: &[u8], value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(self.error("invalid literal").to_string())
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.pos += 1; // {
        let mut fields = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Json::Object(fields));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(self.error("object key must be a string").to_string());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.error("expected `:` after object key").to_string());
            }
            self.pos += 1;
            let value = self.parse_value()?;
            fields.push((key, value));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(fields));
                }
                _ => return Err(self.error("expected `,` or `}` in object").to_string()),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.pos += 1; // [
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(self.error("expected `,` or `]` in array").to_string()),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening quote
        let mut out = Vec::new();
        loop {
            let b = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| self.error("unterminated string").to_string())?;
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(out)
                        .map_err(|_| self.error("string is not valid UTF-8").to_string());
                }
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| self.error("unterminated escape").to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                // Surrogate pair: consume the low surrogate.
                                if self.bytes.get(self.pos) == Some(&b'\\')
                                    && self.bytes.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let scalar = 0x10000
                                            + (((code - 0xD800) as u32) << 10)
                                            + ((low - 0xDC00) as u32);
                                        char::from_u32(scalar)
                                            .ok_or_else(|| "invalid surrogate pair".to_string())?
                                    } else {
                                        return Err("invalid low surrogate".to_string());
                                    }
                                } else {
                                    return Err("lone high surrogate".to_string());
                                }
                            } else {
                                char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode escape".to_string())?
                            };
                            let mut buf = [0_u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(self.error("invalid string escape").to_string()),
                    }
                }
                _ => out.push(b),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut value = 0_u16;
        for _ in 0..4 {
            let b = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| self.error("truncated unicode escape").to_string())?;
            self.pos += 1;
            value = value
                .checked_mul(16)
                .ok_or_else(|| "unicode escape overflow".to_string())?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.error("invalid unicode escape digit").to_string()),
            };
            value += digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number bytes".to_string())?;
        text.parse::<f64>()
            .map(Json::Number)
            .map_err(|_| self.error("invalid number").to_string())
    }
}

/// Normalize an answer exactly like `ab.js`: lowercase, collapse every run of
/// non-alphanumeric characters to one space, and trim.
pub fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    for ch in s.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            out.push(lower);
        } else {
            pending_space = true;
        }
    }
    out
}

/// Acceptable-answer rule mirrored from `ab.js::isCorrect`.
pub fn is_correct(answer: &str, expected: &[String]) -> bool {
    let a = normalize(answer);
    if a.is_empty() {
        return false;
    }
    for e in expected {
        let n = normalize(e);
        if n.is_empty() {
            continue;
        }
        if a == n {
            return true;
        }
        if a.len() > 2 && (a.starts_with(&n) || n.starts_with(&a)) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "version": 1,
      "scenarios": [
        {"id":"a","category":"x","question":"Q1?","expected":["A.","a"]},
        {"id":"b","question":"Q2?","expected":["B."]}
      ]
    }"#;

    #[test]
    fn parses_required_fields() {
        let scenarios = parse_str(SAMPLE).unwrap();
        assert_eq!(scenarios.len(), 2);
        assert_eq!(scenarios[0].id, "a");
        assert_eq!(scenarios[0].category.as_deref(), Some("x"));
        assert_eq!(scenarios[1].expected, vec!["B.".to_string()]);
    }

    #[test]
    fn rejects_missing_required_field() {
        let err = parse_str(r#"{"scenarios":[{"id":"a","question":"Q"}]}"#).unwrap_err();
        assert!(err.contains("expected"), "{err}");
    }

    #[test]
    fn normalizes_like_ab_js() {
        assert_eq!(
            normalize(" The capital of France is Paris. "),
            "the capital of france is paris"
        );
        assert!(is_correct("Paris.", &["Paris.".into()]));
        assert!(is_correct(
            "The capital of France is Paris. Extra",
            &["The capital of France is Paris.".into()]
        ));
        assert!(!is_correct("", &["Paris.".into()]));
    }
}
