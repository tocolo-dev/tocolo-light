use super::*;
use tocolo::{AnthropicMessages, Quality, RequestCount};

fn messages(c: &Counter, blocks: Value) -> RequestCount {
    let wire: AnthropicMessages = serde_json::from_value(json!({
        "messages":[{"role":"user","content":blocks}]
    }))
    .unwrap();
    let count = c.anthropic_messages_detailed(&wire).unwrap();
    assert_eq!(count.quality, Quality::Estimate);
    assert_eq!(count.breakdown.checked_total().unwrap(), count.total);
    #[cfg(feature = "cli")]
    {
        let profile = c.profile_anthropic(&wire, None).unwrap();
        assert_eq!(profile.total, count.total);
        assert_eq!(
            profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
            count.total
        );
    }
    count
}

#[test]
fn native_citations_charge_one_instruction_and_keep_prefix_order() {
    let marker = json!({"type":"ephemeral"});
    let plain = json!({"type":"text","text":"Read this.","cache_control":marker});
    let text = "관측소\n어제 비가 왔어요. 오늘은 맑아요.";
    let mut document = json!({"type":"document","source":{
        "type":"text","media_type":"text/plain","data":text
    },"cache_control":marker});
    let mut cited = document.clone();
    cited["citations"] = json!({"enabled":true});
    document["citations"] = json!({"enabled":false});
    for (id, envelope, intro) in [
        ("claude-haiku-4-5", 36, 482),
        ("claude-sonnet-4-6", 37, 483),
        ("claude-opus-4-6", 37, 483),
        ("claude-opus-4-7", 40, 722),
        ("claude-haiku-5-5", 40, 722),
        ("claude-opus-5-5", 40, 722),
        ("claude-sonnet-5-5", 40, 805),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        let ordinary = messages(&c, json!([plain, document]));
        let first = messages(&c, json!([plain, cited]));
        assert!(ordinary.warnings.is_empty());
        assert_eq!(first.total, ordinary.total + intro + 2 * 16, "{id}");
        assert_eq!(first.cached_input_tokens, Some(first.total));
        let mut later = cited.clone();
        later.as_object_mut().unwrap().remove("cache_control");
        let two = messages(&c, json!([plain, cited, later]));
        assert_eq!(two.warnings, ["anthropic_citation_overhead_estimated"]);
        assert_eq!(
            two.total,
            first.total + envelope + 2 * 16 + c.text_tokens(text).unwrap()
        );
        assert_eq!(two.cached_input_tokens, Some(first.total));
        let late = messages(&c, json!([plain, document, later]));
        assert_eq!(late.cached_input_tokens, Some(ordinary.total));
        assert_eq!(late.total + 2 * 16, two.total);
    }
}

#[test]
fn cited_replies_charge_markers_at_the_marked_block_without_copying_the_quote() {
    let body = json!({"messages":[
        {"role":"user","content":[
            {"type":"document", "source":{"type":"text","media_type":"text/plain","data":"One. Two."},
             "citations":{"enabled":true}, "cache_control":{"type":"ephemeral"}},
            {"type":"text","text":"Quote the two numbers."}]},
        {"role":"assistant","content":[
            {"type":"text","text":"First, one.","cache_control":{"type":"ephemeral"}},
            {"type":"text","text":"Then two."}]},
        {"role":"user","content":"Continue."}
    ]});
    let one = json!({"type":"char_location","document_index":0,"start_char_index":0,
        "end_char_index":4, "cited_text":"One."});
    let two = json!({"type":"char_location","document_index":0,"start_char_index":5,
        "end_char_index":9, "cited_text":"Two."});
    for (model, first) in [("claude-haiku-4-5", 16), ("claude-sonnet-5-5", 18)] {
        let c = Counter::new(model, Options::default()).unwrap();
        let count = |body: &Value| {
            let input = serde_json::from_value(body.clone()).unwrap();
            let result = c.anthropic_messages_detailed(&input).unwrap();
            assert_eq!(result.quality, Quality::Estimate);
            assert_eq!(result.total, result.breakdown.checked_total().unwrap());
            #[cfg(feature = "cli")]
            {
                let profile = c.profile_anthropic(&input, None).unwrap();
                assert_eq!(
                    result.total,
                    profile.sections.iter().map(|s| s.tokens).sum::<u64>()
                );
                assert_eq!(profile.breakdown, result.breakdown);
            }
            result
        };
        let base = count(&body);
        for (a, b, early, extra) in [
            (Value::Null, json!([]), 0, 0),
            (json!([one]), json!([]), first, first),
            (json!([]), json!([two]), 0, first),
            (json!([one]), json!([two]), first, 2 * first),
            (json!([one, two]), json!([]), first + 4, first + 4),
            (json!([one, two, one]), json!([]), first + 8, first + 8),
        ] {
            let mut request = body.clone();
            request["messages"][1]["content"][0]["citations"] = a;
            request["messages"][1]["content"][1]["citations"] = b;
            let current = count(&request);
            assert_eq!(current.breakdown.text, base.breakdown.text);
            assert_eq!(current.total, base.total + extra);
            assert_eq!(
                current.cached_input_tokens.unwrap(),
                base.cached_input_tokens.unwrap() + early
            );
            assert_eq!(
                current
                    .warnings
                    .iter()
                    .any(|w| w == "anthropic_citation_history_estimated"),
                extra != 0
            );
        }
        let mut request = body.clone();
        let refs = "/messages/1/content/0/citations";
        request["messages"][1]["content"][0]["citations"] = json!([one]);
        let marked = count(&request);
        request.pointer_mut(refs).unwrap()[0]["cited_text"] = json!("quote ".repeat(1000));
        assert_eq!(count(&request), marked);
        for (unknown, extra) in [
            (json!([{"type":"page_location"}]), 0),
            (json!([one, {"type":"page_location"}]), first),
        ] {
            *request.pointer_mut(refs).unwrap() = unknown;
            let unsupported = count(&request);
            assert_eq!(unsupported.total, base.total + extra);
            assert!(
                unsupported
                    .warnings
                    .iter()
                    .any(|w| w == "anthropic_citation_history_not_fully_counted")
            );
        }
        // A document in a later turn cannot retroactively activate a marker.
        request["messages"].as_array_mut().unwrap().swap(0, 2);
        *request.pointer_mut(refs).unwrap() = json!([one]);
        let before = count(&request);
        assert!(
            before
                .warnings
                .iter()
                .any(|w| w == "anthropic_citation_history_not_fully_counted")
        );
        *request.pointer_mut(refs).unwrap() = json!([]);
        assert_eq!(before.total, count(&request).total);
    }
}

#[test]
fn source_kinds_control_chunking_and_metadata() {
    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let text = "One. Two. Three.";
    let plain = json!({"type":"document","source":{
        "type":"text","media_type":"text/plain","data":text
    },"citations":{"enabled":true}});
    let mut encoded = plain.clone();
    encoded["source"] =
        json!({"type":"base64","media_type":"text/plain","data":STANDARD.encode(text)});
    let counted = messages(&c, json!([plain]));
    assert_eq!(messages(&c, json!([encoded])), counted);
    let mut custom = plain.clone();
    custom["source"] = json!({"type":"content","content":[{"type":"text","text":text}]});
    let one = messages(&c, json!([custom]));
    assert_eq!(counted.total - one.total, (37 - 29) + 2 * 16);
    custom["title"] = json!("Report");
    custom["context"] = json!("Draft");
    assert_eq!(
        messages(&c, json!([custom])).total,
        one.total + 11 + 14 + c.text_tokens("Report").unwrap() + c.text_tokens("Draft").unwrap()
    );
}

#[test]
fn custom_text_blocks_charge_interior_text_and_only_preceding_citations() {
    for (model, later, text) in [
        ("claude-haiku-4-5", 15, 15),
        ("claude-sonnet-4-6", 15, 15),
        ("claude-sonnet-5-5", 16, 15),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let chunk = json!({"type":"text","text":"학교 운동장에 도착했습니다."});
        let mut doc = json!({"type":"document","source":{"type":"content","content":[chunk]},
            "citations":{"enabled":true}});
        doc["source"]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
        let first = messages(&c, json!([doc]));
        for _ in 0..8 {
            doc["source"]["content"]
                .as_array_mut()
                .unwrap()
                .push(chunk.clone());
        }
        let full = messages(&c, json!([doc]));
        assert_eq!(full.total - first.total, 8 * (text + later), "{model}");
        assert_eq!(full.cached_input_tokens, Some(first.total));
        doc["citations"]["enabled"] = json!(false);
        let off = messages(&c, json!([doc]));
        assert_eq!(off.breakdown.text, 9 * text);
        assert_eq!(off.total - off.cached_input_tokens.unwrap(), 8 * text);
    }
}

#[cfg(feature = "pdf")]
#[test]
fn page_grid_uses_physical_aspect_ratio_and_inherited_boxes() {
    use lopdf::{Document, Object};
    // Grid sizes on a selection of page shapes. A 613 point width adds
    // a patch column before the budget forces another resize.
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    for (w, h, grid) in [
        (612, 792, 1530),
        (613, 792, 1540),
        (792, 612, 1530),
        (595, 842, 1551),
        (900, 300, 1064),
        (700, 700, 1521),
        (432, 288, 1568),
        (0, 0, 1568),
    ] {
        let mut doc = Document::load_mem(include_bytes!("../fixtures/two-pages.pdf")).unwrap();
        let boxes = vec![
            Object::from(4),
            Object::from(-10),
            (4 + w).into(),
            (h - 10).into(),
        ];
        for id in doc.get_pages().into_values() {
            let page = doc.get_object_mut(id).unwrap().as_dict_mut().unwrap();
            page.remove(b"MediaBox");
            let parent = page.get(b"Parent").unwrap().as_reference().unwrap();
            doc.get_object_mut(parent)
                .unwrap()
                .as_dict_mut()
                .unwrap()
                .set("MediaBox", Object::Array(boxes.clone()));
        }
        let mut bytes = vec![];
        doc.save_to(&mut bytes).unwrap();
        let pdf = c.pdf_bytes(&bytes).unwrap();
        assert_eq!(pdf.visual_allowance, 2 * grid, "{w} {h}");
        let mut block = json!({"type":"document","source":{
            "type":"base64","media_type":"application/pdf","data":STANDARD.encode(&bytes)
        }});
        let base = messages(&c, json!([block]));
        assert_eq!(base.breakdown.pdf, pdf.tokens);
        block["citations"] = json!({"enabled":true});
        let cited = messages(&c, json!([block]));
        assert_eq!(cited.total, base.total + 805 + 2 * (16 + 2));
    }
}
#[test]
fn responses_pdf_detail_is_validated_before_decoding() {
    for detail in [
        json!("auto"),
        json!("low"),
        json!("high"),
        json!("original"),
        json!("medium"),
        json!("bogus"),
        Value::Null,
        json!(1),
        json!({}),
    ] {
        let valid = matches!(detail.as_str(), Some("auto" | "low" | "high"));
        let file = json!({"type":"input_file","filename":"test.pdf","file_data":"JVBERi0=","detail":detail});
        for item in [
            json!({"role":"user","content":[file]}),
            json!({"type":"function_call_output","call_id":"id","output":[file]}),
        ] {
            let parsed =
                serde_json::from_value::<tocolo::ResponsesRequest>(json!({"input":[item]}));
            assert_eq!(parsed.is_ok(), valid, "{detail}");
            if let Ok(wire) = parsed {
                assert_eq!(
                    wire,
                    serde_json::from_value(serde_json::to_value(&wire).unwrap()).unwrap()
                );
            }
        }
    }
}

#[cfg(feature = "pdf")]
fn sample_scan(placement: &str, width: i32) -> Vec<u8> {
    scan_document(placement, width, 792, |_, _, _| {})
}

#[cfg(feature = "pdf")]
fn scan_document(
    placement: &str,
    width: i32,
    height: i32,
    edit: impl FnOnce(&mut lopdf::Document, lopdf::ObjectId, lopdf::ObjectId),
) -> Vec<u8> {
    use lopdf::{Document, Stream, dictionary};
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let id = doc.add_object(Stream::new(
        dictionary! {
            "Type"=>"XObject","Subtype"=>"Image","Width"=>1,"Height"=>1,
            "BitsPerComponent"=>8,"ColorSpace"=>"DeviceGray",
        },
        vec![127],
    ));
    let stream = doc.add_object(Stream::new(dictionary! {}, placement.as_bytes().to_vec()));
    let page = doc.add_object(dictionary! {
        "Type"=>"Page","Parent"=>pages,"MediaBox"=>vec![0.into(),0.into(),width.into(),height.into()],
        "Resources"=>dictionary!{"XObject"=>dictionary!{"Test"=>id}},
        "Contents"=>stream
    });
    doc.objects.insert(
        pages,
        dictionary! {"Type"=>"Pages","Kids"=>vec![page.into()],"Count"=>1}.into(),
    );
    edit(&mut doc, pages, page);
    let root = doc.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages});
    doc.trailer.set("Root", root);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

#[cfg(feature = "pdf")]
fn input_file(bytes: &[u8], detail: &str) -> Value {
    json!({"type":"input_file","filename":"test.pdf","file_data":STANDARD.encode(bytes),"detail":detail})
}

#[cfg(feature = "pdf")]
fn responses_document(c: &Counter, input: Value) -> RequestCount {
    let req = serde_json::from_value(json!({"input":input})).unwrap();
    let count = c.openai_responses(&req).unwrap();
    assert_eq!(count.total, count.breakdown.checked_total().unwrap());
    assert_eq!(count.quality, Quality::Estimate);
    #[cfg(feature = "cli")]
    {
        let profile = c.profile_responses(&req, None).unwrap();
        assert_eq!(profile.total, count.total);
        assert_eq!(profile.breakdown, count.breakdown);
        assert_eq!(
            profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
            count.total
        );
    }
    count
}

#[cfg(feature = "pdf")]
#[test]
fn responses_distinguish_selectable_text_scans_and_detail_per_file() {
    let text = include_bytes!("../fixtures/two-pages.pdf");
    let scan = sample_scan("q 612 0 0 792 0 0 cm /Test Do Q", 612);
    let prompt = json!({"type":"input_text","text":"Read the attachment."});
    // A 612 x 792 point scan uses three low-detail cells of 256 or
    // a 43 x 55 high-detail grid. Nano scales by 3/2 instead of 6/5.
    for (model, low, high, default_high) in [
        ("gpt-5-mini", 954, 2876, false),
        ("gpt-5-nano", 1184, 3585, false),
        ("gpt-5.5", 954, 2876, false),
        ("gpt-5.6-luna", 954, 2876, true),
        ("gpt-6.1-terra", 954, 2876, true),
        ("gpt-6.3-astra", 954, 2876, true),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let plain = c.pdf_bytes(text).unwrap();
        let extracted = plain.extracted_text.unwrap().tokens;
        assert_eq!(plain.visual_allowance, 2 * 1105);
        for (detail, large) in [("auto", default_high), ("high", true), ("low", false)] {
            let result = responses_document(
                &c,
                json!([{"role":"user","content":[prompt,input_file(&scan,detail)]}]),
            );
            assert_eq!(result.breakdown.pdf, if large { high } else { low });
            assert_eq!(
                result.total,
                result.breakdown.pdf + c.text_tokens("Read the attachment.").unwrap() + 6
            );
            let decoded = responses_document(
                &c,
                json!([{"role":"user","content":[prompt,input_file(text,detail)]}]),
            );
            assert_eq!(
                decoded.breakdown.pdf,
                extracted + 2 * 13 + if large { 9 } else { 4 }
            );
            assert!(decoded.warnings[0].contains("page layout"));
        }
        let mixed = responses_document(
            &c,
            json!([
                {"role":"user","content":[input_file(&scan,"low"),prompt]},
                {"type":"function_call","name":"look","arguments":"{}","call_id":"one"},
                {"type":"function_call_output","call_id":"one","output":[input_file(text,"high")]}
            ]),
        );
        assert_eq!(mixed.breakdown.pdf, low + 9 + 2 * 13 + extracted);
        assert_eq!(
            mixed
                .warnings
                .iter()
                .filter(|w| w.contains("page layout"))
                .count(),
            1
        );
        assert!(super::responses(input_file(text, "high")).is_err());
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_fall_back_when_the_image_geometry_is_uncertain() {
    let c = Counter::new("gpt-6.1-terra", Options::default()).unwrap();
    for commands in [
        "q 112 0 0 112 640 0 cm /Test Do Q",
        "q 112 1 0 112 0 0 cm /Test Do Q",
        "q 0 0 0 112 0 0 cm /Test Do Q",
        "q 40 40 30 20 re W n 612 0 0 792 0 0 cm /Test Do Q",
        "q 312 0 0 180 0 0 cm /Test Do Q 10 20 40 50 re f",
        "q 612 0 0 792 0 0 cm /Test Do /Test Do Q",
        "q 612 0 0 792 0 0 cm /Missing Do Q",
        "q 612 0 0 792 0 0 cm Q /Test Do",
        "q 1 0 0 1 0 0 cm 612 0 0 792 0 0 cm /Test Do Q",
        "q 0 0 612 792 re B W n 612 0 0 792 0 0 cm /Test Do Q",
        "q 0 0 612 792 re 10 10 20 20 re W n 612 0 0 792 0 0 cm /Test Do Q",
        "q 0 0 612 792 re 10 10 20 20 30 30 c W n 612 0 0 792 0 0 cm /Test Do Q",
    ] {
        let file = input_file(&sample_scan(commands, 612), "high");
        let result = responses_document(&c, json!([{"role":"user","content":[file]}]));
        assert_eq!(result.breakdown.pdf, 1105);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("fixed visual allowance"))
        );
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_respect_graphics_state_and_reject_ambiguous_figures() {
    let c = Counter::new("gpt-5.4", Options::default()).unwrap();
    let scan = "612 0 0 792 0 0 cm /Test Do";
    let check = |commands: &str, expected| {
        let bytes = composed_pdf(&[commands]);
        let text = c.pdf_bytes(&bytes).unwrap().extracted_text.unwrap().tokens;
        let result = responses_document(
            &c,
            json!([{"role":"user","content":[input_file(&bytes,"high")]}]),
        );
        assert_eq!(result.breakdown.pdf - text, expected, "{commands}");
    };
    check(&format!("q 0 0 612 792 re W n {scan} Q"), 2876);
    check(&format!("q 8 8 20 20 re W n {scan} Q"), 1105);
    check(&format!("q 8 8 20 20 re W n Q q {scan} Q"), 2876);
    check(&format!("q {scan} Q q 8 8 20 20 re W* n Q"), 2876);
    check("q 612 0 0 792 0 0 cm q Q /Test Do Q", 2876);
    check(
        "q 144 0 0 144 0 0 cm /Test Do Q BT /F1 12 Tf (A) Tj 500 700 Td ET",
        1105,
    );
    check(
        "0 0 m 80 0 l 40 60 l h f 80 0 m 160 0 l 120 60 l h f 0 0 m 160 0 l S",
        1105,
    );
    check(
        "24 36 266 600 re f 294 36 266 300 re f 24 36 m 564 36 l 1 w S",
        2150,
    );
}

#[cfg(feature = "pdf")]
#[test]
fn responses_use_clipped_figure_bounds_only_on_patch_models() {
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let older = Counter::new("gpt-4o", Options::default()).unwrap();
    // Direct preflights on a US Letter page, including ten prompt and
    // framing tokens. The edges clip the padding around the figure.
    for (placement, detail, expected) in [
        ("144 0 0 144 0 0", "high", 355),
        ("144 0 0 144 234 324", "low", 350),
        ("360 0 0 360 0 0", "high", 859),
        ("360 0 0 360 126 216", "high", 922),
        ("480 0 0 540 40 100", "high", 1686),
        ("516 0 0 522 65 130", "low", 964),
        ("612 0 0 792 1 0", "high", 2886),
    ] {
        let bytes = sample_scan(&format!("q {placement} cm /Test Do Q"), 612);
        let request = json!([{"role":"user","content":[
            {"type":"input_text","text":"Read the attachment."},input_file(&bytes,detail)
        ]}]);
        assert_eq!(
            responses_document(&c, request.clone()).total,
            expected,
            "{placement}"
        );
        assert_eq!(c.pdf_bytes(&bytes).unwrap().visual_allowance, 1105);
        assert_eq!(responses_document(&older, request).breakdown.pdf, 1105);
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_use_the_extent_of_a_simple_caption() {
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    for (position, expected) in [
        ("90 266 Td", 507),
        ("94 225 Td", 507),
        ("35 725 Td", 1602),
        ("1 0 0 1 35 725 Tm", 1602),
    ] {
        let content =
            format!("q 312 0 0 190 80 64 cm /Test Do Q BT /F1 10 Tf {position} (Lab notes) Tj ET");
        let bytes = composed_pdf(&[&content]);
        let req = json!([{"role":"user","content":[{"type":"input_text","text":"Read the attachment."},input_file(&bytes,"high")]}]);
        assert_eq!(responses_document(&c, req).total, expected, "{position}");
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_distinguish_a_simple_mark_from_a_bar_chart() {
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let axis = "1 w 24 36 m 564 36 l S";
    for (bars, detail, expected) in [
        ("24 36 536 600 re f", "high", 35),
        ("24 36 266 600 re f 294 36 266 300 re f", "low", 30),
        ("24 36 266 600 re f 294 36 266 300 re f", "high", 2160),
    ] {
        let bytes = sample_scan(&format!("q 0.1 0.4 0.7 rg {bars} {axis} Q"), 612);
        let req = json!([{"role":"user","content":[{"type":"input_text","text":"Read the attachment."},input_file(&bytes,detail)]}]);
        assert_eq!(responses_document(&c, req).total, expected, "{bars}");
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_scan_grids_and_tiles_have_distinct_boundaries() {
    for (model, w, h, low, high) in [
        ("gpt-4o", 612, 792, 797, 802),
        ("gpt-4.1", 450, 515, 457, 802),
        ("gpt-4.1", 525, 960, 797, 1142),
        ("gpt-6.1-terra", 100, 100, 340, 345),
        ("gpt-6.3-astra", 275, 1025, 954, 2802),
        ("gpt-6.1-terra", 96, 1024, 647, 1420),
        ("gpt-6.1-terra", 96, 1025, 954, 2802),
        ("gpt-6.1-terra", 96, 1536, 954, 4146),
        ("gpt-6.1-terra", 96, 1537, 954, 6201),
        ("gpt-6.3-astra", 180, 1800, 954, 7238),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let bytes = scan_document(
            &format!("q {w} 0 0 {h} 0 0 cm /Test Do Q"),
            w,
            h,
            |_, _, _| {},
        );
        for (detail, allowance) in [("low", low), ("high", high)] {
            let file = input_file(&bytes, detail);
            let result = responses_document(&c, json!([{"role":"user","content":[file]}]));
            assert_eq!(result.breakdown.pdf, allowance, "{model} {w} {h} {detail}");
        }
    }
}

#[cfg(feature = "pdf")]
#[test]
fn inherited_resources_and_intersected_crop_are_resolved_per_page() {
    let gpt = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    for (indirect, on_parent) in [(false, false), (false, true), (true, true)] {
        let bytes = scan_document(
            "q 612 0 0 792 0 0 cm /Test Do Q",
            612,
            792,
            |doc, pages, page| {
                use lopdf::Object;
                let resources = doc
                    .get_dictionary_mut(page)
                    .unwrap()
                    .remove(b"Resources")
                    .unwrap();
                let resources = if indirect {
                    Object::Reference(doc.add_object(resources))
                } else {
                    resources
                };
                doc.get_dictionary_mut(pages)
                    .unwrap()
                    .set("Resources", resources);
                // Intersect the CropBox with the MediaBox to get 612 x 240.
                let crop = doc.add_object(Object::Array(vec![
                    (-5).into(),
                    60.into(),
                    620.into(),
                    300.into(),
                ]));
                doc.get_dictionary_mut(if on_parent { pages } else { page })
                    .unwrap()
                    .set("CropBox", crop);
            },
        );
        let result = responses_document(
            &gpt,
            json!([{"role":"user","content":[input_file(&bytes,"high")]}]),
        );
        assert_eq!(result.breakdown.pdf, 915);
        assert_eq!(claude.pdf_bytes(&bytes).unwrap().visual_allowance, 1232);
    }
}

#[cfg(feature = "pdf")]
fn composed_pdf(pages: &[&str]) -> Vec<u8> {
    use lopdf::{Object, Stream, dictionary};
    scan_document(pages[0], 612, 792, |doc, parent, page| {
        let mut kids = vec![page.into()];
        let font = doc.add_object(dictionary! {
            "Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica","Encoding"=>"WinAnsiEncoding"
        });
        let first = doc.get_dictionary_mut(page).unwrap();
        first
            .get_mut(b"Resources")
            .unwrap()
            .as_dict_mut()
            .unwrap()
            .set("Font", dictionary! {"F1"=>font});
        let template = first.clone();
        for page in &pages[1..] {
            let content = doc.add_object(Stream::new(dictionary! {}, page.as_bytes().to_vec()));
            let mut copy = template.clone();
            copy.set("Contents", content);
            kids.push(doc.add_object(copy).into());
        }
        let tree = doc.get_dictionary_mut(parent).unwrap();
        tree.set("Count", kids.len() as i64);
        tree.set("Kids", Object::Array(kids));
    })
}

#[cfg(feature = "pdf")]
#[test]
fn responses_empty_text_allowance_belongs_to_the_whole_file() {
    let c = Counter::new("gpt-6.1-terra", Options::default()).unwrap();
    let scan = "q 612 0 0 792 0 0 cm /Test Do Q";
    let text = "BT /F1 10 Tf 30 720 Td (River.) Tj ET";
    let layer = format!("{scan} {text}");
    for (detail, file, raster) in [("high", 9, 2876 - 9 - 17), ("low", 4, 954 - 4 - 17)] {
        let verify = |pages: &[&str], extra| {
            let bytes = composed_pdf(pages);
            let extracted = c.pdf_bytes(&bytes).unwrap().extracted_text.unwrap().tokens;
            let count = responses_document(
                &c,
                json!([{"role":"user","content":[input_file(&bytes,detail)]}]),
            );
            assert_eq!(
                count.breakdown.pdf,
                extracted + file + extra,
                "{detail} {pages:?}"
            );
        };
        verify(&["", ""], 16);
        verify(&[scan, scan], 2 * raster + 17);
        verify(&[scan, text], raster + 13);
        verify(&[text, scan], raster + 13);
        verify(&["", &layer], raster + 13);
        verify(&[&layer, &layer], 2 * raster + 26);
        verify(&[text, scan, text], raster + 26);
        let uncertain = format!("{scan} {scan} {text}");
        verify(&[scan, &uncertain], raster + 1105);
        verify(&[&uncertain, scan], raster + 1105);
    }
}

#[cfg(feature = "pdf")]
#[test]
fn responses_collapse_short_pdf_gaps_only_during_native_request_counting() {
    let c = Counter::new("gpt-5-mini", Options::default()).unwrap();
    for n in 1..=6 {
        let line = ["", "pine", "larch", "oak", "elm"].join(&" ".repeat(n));
        let bytes = composed_pdf(&[&format!("BT /F1 10 Tf 30 720 Td ({line}) Tj ET")]);
        let raw = c.text_tokens(&format!("{line}\n")).unwrap();
        assert_eq!(
            c.pdf_bytes(&bytes).unwrap().extracted_text.unwrap().tokens,
            raw
        );
        let count = responses_document(
            &c,
            json!([{"role":"user","content":[input_file(&bytes,"low")]}]),
        );
        let expected = if n < 4 {
            c.text_tokens(" pine larch oak elm\n").unwrap()
        } else {
            raw
        };
        assert_eq!(count.breakdown.pdf, 4 + 13 + expected);
    }
}

#[cfg(feature = "pdf")]
#[test]
fn an_uncertain_page_preserves_the_other_page_estimates() {
    let gpt = Counter::new("gpt-6.1-terra", Options::default()).unwrap();
    let bytes = scan_document(
        "q 612 0 0 792 0 0 cm /Test Do Q",
        612,
        792,
        |doc, pages, page| {
            use lopdf::{Object, Stream, dictionary};
            let data = doc.add_object(Stream::new(
                dictionary! {},
                b"30 40 50 60 re f 10 20 m 11 22 18 30 30 40 c S".to_vec(),
            ));
            let second = doc.add_object(dictionary! {"Type"=>"Page","Parent"=>pages,
            "MediaBox"=>vec![0.into(),0.into(),612.into(),792.into()], "Contents"=>data});
            let tree = doc.get_dictionary_mut(pages).unwrap();
            tree.set("Kids", Object::Array(vec![page.into(), second.into()]));
            tree.set("Count", 2);
        },
    );
    for (detail, expected, fallback) in [("high", 2876 + 1105, true), ("low", 954, false)] {
        let count = responses_document(
            &gpt,
            json!([{"role":"user","content":[input_file(&bytes,detail)]}]),
        );
        assert_eq!(count.breakdown.pdf, expected);
        assert_eq!(
            count
                .warnings
                .iter()
                .any(|s| s.contains("fixed visual allowance")),
            fallback
        );
    }
}
