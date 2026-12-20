#![forbid(unsafe_code)]
use std::{
    env, fs,
    io::{self, Read},
};
type Job = (String, String, u8, String, usize, bool);
fn main() {
    let mut texts = Vec::new();
    for file in env::args().skip(1) {
        texts.extend(serde_json::from_slice::<Vec<String>>(&fs::read(file).unwrap()).unwrap());
    }
    let mut request = String::new();
    io::stdin().read_to_string(&mut request).unwrap();
    let jobs: Vec<Job> = serde_json::from_str(&request).unwrap();
    for (spec, path, profile, word, cutoff, timed) in jobs {
        let buf = fs::read(path).unwrap();
        let words = if word.is_empty() {
            Vec::new()
        } else {
            fs::read(word).unwrap()
        };
        let result = light::v3::probe::run(&spec, &buf, profile, &words, cutoff, &texts, timed);
        println!("{}", serde_json::to_string(&result).unwrap());
    }
}
