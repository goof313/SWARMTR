//! Where a rig keeps its address and its node.

use std::io::Write;
use std::path::{Path, PathBuf};

use matter_core::keys::Address;

/// The address a miner's own blocks pay to, and the node it mines against.
pub struct Config {
    pub address: Address,
    pub node: String,
}

fn config_path() -> PathBuf {
    // Beside the executable, so a rig can be moved as one folder.
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("config.json")))
        .unwrap_or_else(|| PathBuf::from("config.json"))
}

fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let at = text.find(&format!("\"{key}\""))?;
    let rest = &text[at + key.len() + 2..];
    let open = rest.find('"')?;
    let after = &rest[open + 1..];
    let close = after.find('"')?;
    Some(&after[..close])
}

impl Config {
    pub fn path() -> PathBuf {
        config_path()
    }

    pub fn load(p: &Path) -> Option<Config> {
        let text = std::fs::read_to_string(p).ok()?;
        let address = Address::parse(field(&text, "address")?).ok()?;
        let node = field(&text, "node").unwrap_or("http://127.0.0.1:8645").to_string();
        Some(Config { address, node })
    }

    pub fn save(&self, p: &Path) -> std::io::Result<()> {
        let body = format!(
            "{{\n  \"address\": \"{}\",\n  \"node\": \"{}\"\n}}\n",
            self.address.to_text(),
            self.node
        );
        std::fs::write(p, body)
    }

    /// Ask for an address on first run. The address is checked here rather than
    /// at the first payout: it carries a checksum, so a typo is caught now
    /// instead of sending a rig's whole earnings somewhere unspendable.
    pub fn prompt() -> Option<Config> {
        println!("\nFirst run. SWARMTR needs the MATTER address your blocks should pay to.");
        println!("Make one in MATTER-WALLET if you have not already:");
        println!("  https://github.com/goof313/MATTER-WALLET\n");
        loop {
            print!("Your MATTER address (or blank to quit): ");
            std::io::stdout().flush().ok();
            let mut line = String::new();
            if std::io::stdin().read_line(&mut line).is_err() {
                return None;
            }
            let t = line.trim();
            if t.is_empty() {
                return None;
            }
            match Address::parse(t) {
                Ok(address) => {
                    print!("Node to mine against [http://127.0.0.1:8645]: ");
                    std::io::stdout().flush().ok();
                    let mut n = String::new();
                    std::io::stdin().read_line(&mut n).ok();
                    let n = n.trim();
                    let node =
                        if n.is_empty() { "http://127.0.0.1:8645".to_string() } else { n.trim_end_matches('/').to_string() };
                    return Some(Config { address, node });
                }
                Err(_) => {
                    println!("  That is not a MATTER address — they start with matter1 and carry a checksum.");
                    println!("  Check it against your wallet and paste it again.\n");
                }
            }
        }
    }
}
