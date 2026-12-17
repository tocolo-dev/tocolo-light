//! Private CLI, differential checker and timing harness for metadata-only estimates.
#![forbid(unsafe_code)]
mod media;
#[allow(dead_code)]
mod metered;

use media::{Counts, Detail, Error, Part, Profile};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};
use tocolo::{AudioDirection, Counter, Options};
use tocolo_light::v2::Estimator;

fn number<T: TryFrom<u64>>(v: &Value) -> Result<T, Error> {
    v.as_u64()
        .and_then(|n| T::try_from(n).ok())
        .ok_or(Error::Invalid)
}

fn detail(v: &Value) -> Result<Detail, Error> {
    match v.as_str() {
        Some("auto") => Ok(Detail::Auto),
        Some("low") => Ok(Detail::Low),
        Some("medium") => Ok(Detail::Medium),
        Some("high") => Ok(Detail::High),
        Some("original") => Ok(Detail::Original),
        _ => Err(Error::Invalid),
    }
}

fn parse(value: &Value) -> Result<Part, Error> {
    let values = value.as_array().ok_or(Error::Invalid)?;
    match (values.first().and_then(Value::as_str), values.as_slice()) {
        (Some("image"), [_, w, h, d]) => Ok(Part::Image {
            width: number(w)?,
            height: number(h)?,
            detail: detail(d)?,
        }),
        (Some("audio"), [_, f, r]) => Ok(Part::Audio {
            frames: number(f)?,
            rate: number(r)?,
        }),
        (Some("video"), [_, w, h, d, ms, a]) => Ok(Part::Video {
            width: number(w)?,
            height: number(h)?,
            detail: detail(d)?,
            millis: number(ms)?,
            soundtrack: a.as_bool().ok_or(Error::Invalid)?,
        }),
        _ => Err(Error::Invalid),
    }
}

fn reference(c: &Counter, part: Part) -> Option<u64> {
    let convert = |d| match d {
        Detail::Auto => tocolo::Detail::Auto,
        Detail::Low => tocolo::Detail::Low,
        Detail::High => tocolo::Detail::High,
        Detail::Medium => tocolo::Detail::Medium,
        Detail::Original => tocolo::Detail::Original,
    };
    match part {
        Part::Image {
            width,
            height,
            detail,
        } => Some(c.image(width, height, convert(detail)).ok()?.tokens),
        Part::Audio { frames, rate } => {
            Some(c.audio(frames, rate, AudioDirection::Input).ok()?.tokens)
        }
        Part::Video {
            width,
            height,
            detail,
            millis,
            soundtrack,
        } => {
            let visual = c
                .video(millis, None, Some(width), Some(height), convert(detail))
                .ok()?
                .tokens;
            let audio = if soundtrack {
                c.audio(millis, 1000, AudioDirection::Input).ok()?.tokens
            } else {
                0
            };
            visual.checked_add(audio)
        }
    }
}

struct Model {
    profile: Profile,
    base: Estimator,
    tocolo: Counter,
}

struct Request {
    index: usize,
    parts: Vec<Part>,
    text: String,
}

impl Request {
    fn new(row: &Value, names: &mut Vec<String>, models: &mut Vec<Model>) -> Self {
        let id = row[0].as_str().unwrap();
        let index = names.iter().position(|s| s == id).unwrap_or_else(|| {
            let cache = Path::new(env!("CARGO_MANIFEST_DIR"))
                .ancestors()
                .nth(3)
                .unwrap()
                .join("assets");
            let model = Model {
                profile: Profile::new(id).unwrap(),
                base: Estimator::new(id).unwrap(),
                tocolo: Counter::new(
                    id,
                    Options {
                        cache: Some(&cache),
                        exact_text: false,
                    },
                )
                .unwrap(),
            };
            models.push(model);
            names.push(id.to_owned());
            names.len() - 1
        });
        let parts = row[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| parse(v).unwrap())
            .collect();
        Self {
            index,
            parts,
            text: row[2].as_str().unwrap_or("").to_owned(),
        }
    }
    fn count(&self, models: &[Model]) -> Result<u64, Error> {
        count(models[self.index].profile, &self.parts)?.total()
    }
    fn reference(&self, models: &[Model]) -> Option<u64> {
        self.parts.iter().try_fold(0u64, |a, p| {
            a.checked_add(reference(&models[self.index].tocolo, *p)?)
        })
    }
}

fn count(profile: Profile, parts: &[Part]) -> Result<Counts, Error> {
    parts
        .iter()
        .try_fold(Counts::default(), |sum, &p| sum.plus(profile.count(p)?))
}

fn query(id: &str, parts: &str) -> Result<Value, Error> {
    let profile = Profile::new(id)?;
    let base = Estimator::new(id).map_err(|_| Error::Unsupported)?;
    let rows = serde_json::from_str::<Vec<Value>>(parts).map_err(|_| Error::Invalid)?;
    let items = rows.iter().map(parse).collect::<Result<Vec<_>, _>>()?;
    let mut text = String::new();
    io::stdin()
        .read_to_string(&mut text)
        .map_err(|_| Error::Invalid)?;
    let media = count(profile, &items)?;
    let estimate = base.estimate(&text);
    let sum = media
        .total()?
        .checked_add(estimate.tokens)
        .ok_or(Error::Overflow)?;
    Ok(json!({
        "model":id,"quality":"estimate","method":"lab_metadata_v1",
        "text":{"raw":estimate.tokens,"mode":estimate.mode.name(),"family":estimate.family.name(),
        "method":estimate.method,"sampled":estimate.sampled()},
        "images":media.image,"visual_video":media.video,"audio":media.audio,
        "clipped_audio":media.clipped_audio,"estimated_positions":sum,
        "excludes":["message framing","tools","billing adjustments"],
    }))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let action = args.next().unwrap();
    if action == "count" {
        match query(&args.next().unwrap(), &args.next().unwrap()) {
            Ok(result) => println!("{result:#}"),
            Err(e) => {
                eprintln!("Cannot estimate this input: {e:?}");
                std::process::exit(2);
            }
        }
        return;
    }
    let mut names = Vec::new();
    let mut models = Vec::new();
    let mut requests = Vec::new();
    for file in args {
        for row in serde_json::from_slice::<Vec<Value>>(&fs::read(file).unwrap()).unwrap() {
            requests.push(Request::new(&row, &mut names, &mut models));
        }
    }
    if action == "compare" {
        let records: Vec<_> = requests
            .iter()
            .map(|r| (r.count(&models).ok(), r.reference(&models)))
            .collect();
        println!("{}", serde_json::to_string(&records).unwrap());
        return;
    }
    let ops: &[metered::Method<Request>] = &[
        ("metadata", &|r| r.count(&models).unwrap()),
        ("reference_metadata", &|r| r.reference(&models).unwrap()),
        ("text", &|r| models[r.index].base.tokens(&r.text)),
        ("mixed", &|r| {
            models[r.index].base.tokens(&r.text) + r.count(&models).unwrap()
        }),
    ];
    metered::serve_inputs(
        &requests,
        |r| r,
        ops,
        |items| {
            for r in items {
                assert!(r.count(&models).is_ok() && r.reference(&models).is_some());
            }
        },
    );
}
