//! Make a deterministic double-array trie of pieces observed in calibration.
//! This offline tool accepts no tokenizer file and stores no token ranks.
#![forbid(unsafe_code)]
use std::collections::HashMap;
use std::io::{self, Read};
use std::{env, fs};

const ROOTS: usize = 1 << 16;
const LIMIT: usize = 64;

#[derive(Default)]
struct Node {
    children: Vec<(u8, usize)>,
    mass: u32,
    terminal: bool,
}

fn collect<'a>(text: &'a [u8], cuts: &[u8]) -> HashMap<&'a [u8], u32> {
    assert_eq!(text.len(), cuts.len());
    let mut tally = HashMap::new();
    let mut start = 0;
    while start < cuts.len() {
        match cuts[start] {
            1 => {
                let mut end = start + 1;
                while end < cuts.len() && cuts[end] == 0 {
                    end += 1;
                }
                if (2..=LIMIT).contains(&(end - start)) {
                    *tally.entry(&text[start..end]).or_insert(0) += 1;
                }
                start = end;
            }
            2 => {
                start += 1;
            }
            _ => panic!("unanchored byte in source mask"),
        }
    }
    tally
}

fn tree(entries: &[(&[u8], u32)]) -> Vec<Node> {
    let mut nodes: Vec<Node> = (0..ROOTS).map(|_| Node::default()).collect();
    for &(piece, count) in entries {
        let mut pos = usize::from(u16::from_le_bytes([piece[0], piece[1]]));
        nodes[pos].mass += count;
        for &ch in &piece[2..] {
            // Lexicographic order places shared prefixes together.
            let next = match nodes[pos].children.last() {
                Some(&(c, k)) if c == ch => k,
                _ => {
                    let k = nodes.len();
                    nodes.push(Node::default());
                    nodes[pos].children.push((ch, k));
                    k
                }
            };
            pos = next;
            nodes[pos].mass += count;
        }
        assert!(!nodes[pos].terminal);
        nodes[pos].terminal = true;
    }
    nodes
}

// Assign distinct bases. At lookup, matching the edge label then proves
// that the reached slot belongs to the indicated base. Code zero denotes a
// leaf and reserved empty slots contain no terminal flag or outgoing base.
fn flatten(nodes: &[Node]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..nodes.len())
        .filter(|&j| !nodes[j].children.is_empty())
        .collect();
    order.sort_unstable_by_key(|&i| {
        (
            usize::MAX - nodes[i].children.len(),
            u32::MAX - nodes[i].mass,
            i,
        )
    });
    let size = nodes.len().max(257);
    let mut taken = vec![false; size];
    let mut used = vec![false; size];
    let mut ptr = vec![1usize; 257 * 256];
    let mut base = vec![0usize; nodes.len()];
    let mut max = 0;
    for i in order {
        let edges = &nodes[i].children;
        let cursor = &mut ptr[edges.len() * 256 + usize::from(edges[0].0)];
        let mut b = *cursor;
        loop {
            if b + 255 >= taken.len() {
                taken.resize(taken.len() * 2, false);
                used.resize(used.len() * 2, false);
            }
            if !used[b] && edges.iter().all(|&(c, _)| !taken[b + usize::from(c)]) {
                break;
            }
            b += 1;
        }
        assert!(b < (1 << 23));
        *cursor = b + 1;
        max = max.max(b);
        base[i] = b;
        used[b] = true;
        for &(ch, _) in edges {
            taken[b + usize::from(ch)] = true;
        }
    }
    let mut packed = vec![0u32; ROOTS + max + 256];
    let state = |idx: usize| ((base[idx] as u32) << 9) | (u32::from(nodes[idx].terminal) << 8);
    for (i, slot) in packed.iter_mut().take(ROOTS).enumerate() {
        *slot = state(i);
    }
    for (idx, n) in nodes.iter().enumerate() {
        for &(ch, j) in &n.children {
            let slot = ROOTS + base[idx] + usize::from(ch);
            assert_eq!(packed[slot], 0);
            packed[slot] = state(j) | u32::from(ch);
        }
    }
    packed
}

fn compile(entries: &mut [(&[u8], u32)]) -> Vec<u32> {
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let nodes = tree(entries);
    let table = flatten(&nodes);
    for &(piece, _) in entries.iter() {
        let mut value = table[u16::from_le_bytes([piece[0], piece[1]]) as usize];
        for &ch in &piece[2..] {
            let base = (value >> 9) as usize;
            assert_ne!(base, 0);
            value = table[ROOTS + base + usize::from(ch)];
            assert_eq!(value as u8, ch);
        }
        assert_ne!(value & 256, 0);
    }
    table
}

fn main() {
    let args: Vec<_> = env::args_os().collect();
    let text = fs::read(&args[1]).unwrap();
    let mut mask = Vec::new();
    io::stdin().read_to_end(&mut mask).unwrap();
    let counts = collect(&text, &mask);
    let bytes = counts.len();
    let mut forward: Vec<_> = counts.into_iter().collect();
    let direct = compile(&mut forward);
    let reversed: Vec<_> = forward
        .iter()
        .map(|(p, n)| (p.iter().rev().copied().collect::<Vec<_>>(), *n))
        .collect();
    let mut back: Vec<_> = reversed.iter().map(|(w, n)| (w.as_slice(), *n)).collect();
    let inverse = compile(&mut back);
    let encode = |table: &[u32]| {
        table
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    fs::write(&args[2], encode(&direct)).unwrap();
    fs::write(&args[3], encode(&inverse)).unwrap();
    if let Some(path) = args.get(4) {
        // Optional intermediate for deriving canonically equivalent forms
        // of the aligned pieces. The caller uses a temporary directory.
        let mut buf = Vec::new();
        for (s, _) in forward {
            buf.push(u8::try_from(s.len()).unwrap());
            buf.extend_from_slice(s);
        }
        fs::write(path, buf).unwrap();
    }
    println!("{} {} {}", bytes, direct.len() * 4, inverse.len() * 4);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_and_unknown_rows_do_not_join() {
        let actual = collect(b"XYZabcdepool", &[1, 0, 0, 2, 2, 1, 1, 0, 1, 0, 0, 0]);
        assert_eq!(actual.len(), 3);
        for word in [&b"XYZ"[..], b"de", b"pool"] {
            assert_eq!(actual.get(word), Some(&1));
        }
    }
    #[test]
    fn shared_prefixes_and_zero_edges() {
        let mut words: Vec<(&[u8], u32)> = vec![
            (b"ab", 3),
            (b"abcd", 1),
            (b"abcZ", 1),
            (b"ef\0", 3),
            (b"ef\0c", 2),
            (b"ez\0c", 1),
        ];
        let a = compile(&mut words);
        words.reverse();
        assert_eq!(a, compile(&mut words));
    }
}
