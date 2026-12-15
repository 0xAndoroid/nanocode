use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub struct AxNode {
    pub index: usize,
    pub role: String,
    pub title: String,
    pub value: String,
    pub actions: Vec<String>,
    pub frame: Option<(f64, f64, f64, f64)>,
}

impl AxNode {
    #[must_use]
    pub fn identity_key(&self) -> String {
        format!("{}|{}", self.role, self.title)
    }

    #[must_use]
    pub fn format_line(&self) -> String {
        let short_role = self.role.strip_prefix("AX").unwrap_or(&self.role);
        let mut line = format!("[{}] {}", self.index, short_role);
        if !self.title.is_empty() {
            line.push_str(&format!(" {:?}", self.title));
        }
        if !self.value.is_empty() {
            let trimmed: String = self.value.chars().take(80).collect();
            line.push_str(&format!(" value={trimmed:?}"));
        }
        if let Some((x, y, w, h)) = self.frame {
            line.push_str(&format!(" @({x:.0},{y:.0} {w:.0}x{h:.0})"));
        }
        if !self.actions.is_empty() {
            line.push_str(&format!(" actions=[{}]", self.actions.join(",")));
        }
        line
    }

    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "index": self.index,
            "role": self.role,
            "title": self.title,
            "value": self.value,
            "actions": self.actions,
            "frame": self.frame.map(|(x, y, w, h)| json!({"x": x, "y": y, "w": w, "h": h})),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxDiffResult {
    pub is_diff: bool,
    pub changed: bool,
    pub node_count: usize,
    pub added: usize,
    pub modified: usize,
    pub removed: usize,
    pub text: String,
}

#[derive(Default)]
pub struct AxDiffEngine {
    snapshots: HashMap<i64, Vec<AxNode>>,
}

impl AxDiffEngine {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, pid: i64, nodes: Vec<AxNode>, disable_diff: bool) -> AxDiffResult {
        let node_count = nodes.len();
        let prev = self.snapshots.get(&pid);
        let force_full = disable_diff || crate::stream::sim::mutated(crate::stream::sim::Mutation::SkipAxDiff);
        let result = match prev {
            Some(previous) if !force_full => Self::compute_diff(previous, &nodes),
            _ => {
                let text = if nodes.is_empty() {
                    "(empty AX tree)".to_owned()
                } else {
                    nodes
                        .iter()
                        .map(AxNode::format_line)
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                AxDiffResult {
                    is_diff: false,
                    changed: true,
                    node_count,
                    added: node_count,
                    modified: 0,
                    removed: 0,
                    text,
                }
            }
        };
        self.snapshots.insert(pid, nodes);
        result
    }

    #[must_use]
    pub fn lookup(&self, pid: i64, index: usize) -> Option<&AxNode> {
        self.snapshots
            .get(&pid)?
            .iter()
            .find(|node| node.index == index)
    }

    pub fn invalidate(&mut self, pid: i64) {
        self.snapshots.remove(&pid);
    }

    fn compute_diff(previous: &[AxNode], current: &[AxNode]) -> AxDiffResult {
        let mut prev_by_key: HashMap<(String, usize), &AxNode> = HashMap::new();
        let mut prev_counts: HashMap<String, usize> = HashMap::new();
        for node in previous {
            let key = node.identity_key();
            let occ = prev_counts.entry(key.clone()).or_insert(0);
            prev_by_key.insert((key, *occ), node);
            *occ += 1;
        }

        let mut curr_counts: HashMap<String, usize> = HashMap::new();
        let mut matched_prev: HashMap<(String, usize), bool> = HashMap::new();
        let mut lines = Vec::new();
        let mut added = 0usize;
        let mut modified = 0usize;

        for node in current {
            let key = node.identity_key();
            let occ = curr_counts.entry(key.clone()).or_insert(0);
            let slot = (key, *occ);
            *occ += 1;
            if let Some(old) = prev_by_key.get(&slot) {
                matched_prev.insert(slot, true);
                if old.value != node.value || old.frame != node.frame || old.index != node.index {
                    modified += 1;
                    lines.push(format!("~ {}", node.format_line()));
                }
            } else {
                added += 1;
                lines.push(format!("+ {}", node.format_line()));
            }
        }

        let mut removed = 0usize;
        let mut prev_counts2: HashMap<String, usize> = HashMap::new();
        for node in previous {
            let key = node.identity_key();
            let occ = prev_counts2.entry(key.clone()).or_insert(0);
            let slot = (key, *occ);
            *occ += 1;
            if !matched_prev.contains_key(&slot) {
                removed += 1;
                lines.push(format!("- {}", node.format_line()));
            }
        }

        let changed = added > 0 || modified > 0 || removed > 0;
        let text = if !changed {
            format!("(AX unchanged; {} elements)", current.len())
        } else {
            format!(
                "AX diff (+{added} ~{modified} -{removed} / {} total):\n{}",
                current.len(),
                lines.join("\n")
            )
        };
        AxDiffResult {
            is_diff: true,
            changed,
            node_count: current.len(),
            added,
            modified,
            removed,
            text,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(index: usize, role: &str, title: &str, value: &str) -> AxNode {
        AxNode {
            index,
            role: role.into(),
            title: title.into(),
            value: value.into(),
            actions: vec!["AXPress".into()],
            frame: Some((10.0, 20.0, 100.0, 30.0)),
        }
    }

    #[test]
    fn ax_diff_emits_full_tree_first_then_compact_deltas() {
        let mut engine = AxDiffEngine::new();
        let first = engine.update(
            42,
            vec![
                node(0, "AXButton", "Ship It", ""),
                node(1, "AXTextField", "Title", "Draft"),
            ],
            false,
        );
        assert!(!first.is_diff);
        assert!(first.changed);
        assert!(first.text.contains("[0] Button \"Ship It\""));

        let same = engine.update(
            42,
            vec![
                node(0, "AXButton", "Ship It", ""),
                node(1, "AXTextField", "Title", "Draft"),
            ],
            false,
        );
        assert!(same.is_diff);
        assert!(!same.changed);
        assert!(same.text.contains("AX unchanged"));

        let edited = engine.update(
            42,
            vec![
                node(0, "AXButton", "Ship It", ""),
                node(1, "AXTextField", "Title", "Shipped"),
                node(2, "AXStaticText", "Done", "OK"),
            ],
            false,
        );
        assert!(edited.is_diff);
        assert!(edited.changed);
        assert_eq!(edited.added, 1);
        assert_eq!(edited.modified, 1);
        assert_eq!(edited.removed, 0);
        assert!(edited.text.contains("~ [1] TextField \"Title\" value=\"Shipped\""));
        assert!(edited.text.contains("+ [2] StaticText \"Done\" value=\"OK\""));
        assert_eq!(engine.lookup(42, 1).unwrap().value, "Shipped");
    }
}
