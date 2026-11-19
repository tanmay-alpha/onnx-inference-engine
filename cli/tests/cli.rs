//! End-to-end tests of the `crucible` binary against the linked engine
//! (run with the shared library on the loader path, e.g. LD_LIBRARY_PATH).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FRAUD: &str = "models/fraud/fraud_detector.onnx";

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn crucible(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_crucible"))
        .current_dir(repo())
        .args(args)
        .output()
        .expect("spawn crucible")
}

fn code(o: &Output) -> i32 {
    o.status.code().expect("exit code")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// Write `bytes` to a per-test temp file and return its path.
fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!("crucible-cli-{}-{name}", std::process::id()));
    std::fs::write(&p, bytes).expect("write temp file");
    p
}

// Minimal protobuf encoding for hand-built ONNX models.
fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn ld(field: u64, payload: &[u8]) -> Vec<u8> {
    let mut o = Vec::new();
    varint(field << 3 | 2, &mut o);
    varint(payload.len() as u64, &mut o);
    o.extend_from_slice(payload);
    o
}
fn int_field(field: u64, v: u64) -> Vec<u8> {
    let mut o = Vec::new();
    varint(field << 3, &mut o);
    varint(v, &mut o);
    o
}
/// float32 ValueInfoProto with a static `[1, 2]` shape.
fn value_info(name: &str) -> Vec<u8> {
    let dims: Vec<u8> = [1u64, 2].iter().flat_map(|&d| ld(1, &int_field(1, d))).collect();
    let tensor_type = [int_field(1, 1), ld(2, &dims)].concat();
    [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
}
fn node(op: &str, inputs: &[&str], output: &str) -> Vec<u8> {
    let mut n: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
    n.extend(ld(2, output.as_bytes()));
    n.extend(ld(4, op.as_bytes()));
    n
}
fn model(nodes: &[Vec<u8>], inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut g: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
    g.extend(ld(2, b"g"));
    for i in inputs {
        g.extend(ld(11, &value_info(i)));
    }
    for o in outputs {
        g.extend(ld(12, &value_info(o)));
    }
    let opset = [ld(1, b""), int_field(2, 13)].concat();
    [int_field(1, 8), ld(7, &g), ld(8, &opset)].concat()
}

#[test]
fn info_and_validate_fraud_model() {
    let o = crucible(&["info", "--model", FRAUD, "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(v["abi_version"], 1);
    assert_eq!(v["num_inputs"], 1);
    assert_eq!(v["input_names"], serde_json::json!(["input"]));
    assert_eq!(v["num_nodes"], 3);

    let o = crucible(&["validate", "--model", FRAUD]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).starts_with("OK: "), "{}", stdout(&o));
}

#[test]
fn run_and_benchmark_fraud_model() {
    let input = temp_file("fraud.json", br#"{"shape":[1,7],"data":[0.1,-0.2,0.3,0.0,0.5,1,0]}"#);
    let input = input.to_str().unwrap();

    let o = crucible(&["run", "-m", FRAUD, "-i", input, "--json", "--print-output", "10"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(v["shape"], serde_json::json!([1, 1]));
    let p = v["data_first_n"][0].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&p), "probability {p}");

    let o = crucible(&["benchmark", "-m", FRAUD, "-i", input, "--runs", "5", "--warmup", "0", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!((v["runs"].as_u64(), v["warmup"].as_u64()), (Some(5), Some(0)));
    let (min, p95, max) = (v["min_ms"].as_f64().unwrap(), v["p95_ms"].as_f64().unwrap(), v["max_ms"].as_f64().unwrap());
    assert!(min > 0.0 && min <= p95 && p95 <= max, "{v}");
}

#[test]
fn multi_output_model_returns_first_output() {
    // Two declared outputs; the engine computes only the first and reports
    // the second as absent, which must not be treated as a malformed result.
    let m = temp_file("two_outputs.onnx", &model(
        &[node("Relu", &["X"], "Y"), node("Sigmoid", &["X"], "Z")],
        &["X"],
        &["Y", "Z"],
    ));
    let input = temp_file("two_outputs.json", br#"{"shape":[1,2],"data":[-1.5,2.5]}"#);
    let o = crucible(&["run", "-m", m.to_str().unwrap(), "-i", input.to_str().unwrap(), "--json", "--print-output", "4"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(v["shape"], serde_json::json!([1, 2]));
    assert_eq!(v["data_first_n"], serde_json::json!([0.0, 2.5]));
}

#[test]
fn user_errors_exit_1() {
    let good = temp_file("good.json", br#"{"shape":[1,7],"data":[0,0,0,0,0,0,0]}"#);
    let bad_json = temp_file("bad.json", br#"{"shape":[1,7],"data":[1,2]}"#);
    let two_inputs = temp_file("two_inputs.onnx", &model(&[node("Add", &["A", "B"], "Y")], &["A", "B"], &["Y"]));
    let cases: Vec<(&str, Vec<&str>, &str)> = vec![
        ("unknown flag", vec!["info", "--model", FRAUD, "--bogus"], "--bogus"),
        ("missing subcommand", vec![], "Usage"),
        ("zero runs", vec!["benchmark", "-m", FRAUD, "-i", "x.json", "--runs", "0"], "at least 1"),
        ("missing model", vec!["validate", "--model", "does/not/exist.onnx"], "does/not/exist.onnx"),
        ("missing input", vec!["run", "-m", FRAUD, "-i", "does/not/exist.json"], "cannot read input"),
        ("bad input", vec!["run", "-m", FRAUD, "-i", bad_json.to_str().unwrap()], "!= data length"),
        (
            "input count",
            vec!["run", "-m", two_inputs.to_str().unwrap(), "-i", good.to_str().unwrap()],
            "model has 2 runtime input(s) but 1 tensor(s) were supplied",
        ),
    ];
    for (name, args, needle) in cases {
        let o = crucible(&args);
        assert_eq!(code(&o), 1, "{name}: stderr={}", stderr(&o));
        assert!(stderr(&o).contains(needle), "{name}: stderr={}", stderr(&o));
    }
    // Help and version are successes.
    assert_eq!(code(&crucible(&["--help"])), 0);
    assert_eq!(code(&crucible(&["--version"])), 0);
}
