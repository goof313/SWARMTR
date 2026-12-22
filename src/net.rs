//! Talking to a Matter node.
//!
//! Deliberately small: a miner needs two calls, so it gets a hand-rolled HTTP/1.1
//! client over a plain socket rather than a web stack. Mining rigs are built by
//! people who compile this themselves, and every dependency is something they
//! have to trust and wait for.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use matter_core::hash::{unhex, Hash32};

pub struct Work {
    pub prev: Hash32,
    pub target: Hash32,
    pub task_id: Hash32,
    pub data_hash: Hash32,
    pub height: u64,
    pub dataset_url: Option<String>,
}

fn split_url(url: &str) -> Option<(String, u16, String)> {
    let rest = url.strip_prefix("http://")?;
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse().ok()?),
        None => (hostport.to_string(), 80u16),
    };
    Some((host, port, path.to_string()))
}

fn http(url: &str, method: &str, body: Option<&str>) -> Result<(u16, String), String> {
    let (host, port, path) = split_url(url).ok_or_else(|| format!("{url} is not an http:// address"))?;
    let mut s = TcpStream::connect((host.as_str(), port)).map_err(|e| format!("cannot reach {host}:{port}: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(30))).ok();
    s.set_write_timeout(Some(Duration::from_secs(30))).ok();

    let b = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).map_err(|e| format!("send failed: {e}"))?;

    let mut raw = Vec::new();
    s.read_to_end(&mut raw).map_err(|e| format!("read failed: {e}"))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").ok_or("the node sent a malformed response")?;
    let code: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or("the node sent no status line")?;

    // Connection: close means the body runs to the end, but a chunked reply
    // still arrives in chunks, so strip the framing when it is used.
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut r = rest;
        while let Some((len_line, after)) = r.split_once("\r\n") {
            let n = usize::from_str_radix(len_line.trim().split(';').next().unwrap_or("0").trim(), 16).unwrap_or(0);
            if n == 0 || after.len() < n {
                break;
            }
            out.push_str(&after[..n]);
            r = after[n..].strip_prefix("\r\n").unwrap_or("");
        }
        out
    } else {
        rest.to_string()
    };
    Ok((code, body))
}

/// Pull a string or number out of a flat JSON object. The node's replies are
/// flat by design, so this does not need to be a parser.
pub fn field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let at = body.find(&format!("\"{key}\""))?;
    let rest = body[at + key.len() + 2..].trim_start().strip_prefix(':')?.trim_start();
    if let Some(q) = rest.strip_prefix('"') {
        q.find('"').map(|e| &q[..e])
    } else {
        let end = rest.find([',', '}']).unwrap_or(rest.len());
        Some(rest[..end].trim())
    }
}

fn hash_field(body: &str, key: &str) -> Option<Hash32> {
    unhex(field(body, key)?)?.try_into().ok()
}

pub fn get_work(node: &str) -> Result<Work, String> {
    let (code, body) = http(&format!("{node}/v1/work"), "GET", None)?;
    if code != 200 {
        return Err(format!("the node refused to give out work (HTTP {code}): {body}"));
    }
    Ok(Work {
        prev: hash_field(&body, "prev").ok_or("work carried no parent")?,
        target: hash_field(&body, "target").ok_or("work carried no target")?,
        task_id: hash_field(&body, "task_id").ok_or("work carried no task")?,
        data_hash: hash_field(&body, "data_hash").ok_or("work carried no dataset hash")?,
        height: field(&body, "height").and_then(|h| h.parse().ok()).ok_or("work carried no height")?,
        dataset_url: field(&body, "dataset_url").filter(|u| !u.is_empty() && *u != "null").map(str::to_string),
    })
}

/// Hand a winning nonce to the node, which builds the block around it.
///
/// Returns the height on success. A rejection is not an error worth stopping
/// for: the usual cause is that somebody else found this height first.
pub fn submit(node: &str, nonce: u64, miner: &str, prev: &Hash32) -> Result<Result<u64, String>, String> {
    let body = format!(
        "{{\"nonce\":{nonce},\"miner\":\"{miner}\",\"prev\":\"{}\"}}",
        matter_core::hash::hex(prev)
    );
    let (code, text) = http(&format!("{node}/v1/submit-work"), "POST", Some(&body))?;
    if code == 200 {
        Ok(Ok(field(&text, "height").and_then(|h| h.parse().ok()).unwrap_or(0)))
    } else {
        Ok(Err(field(&text, "error").unwrap_or(&text).to_string()))
    }
}
