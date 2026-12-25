use assert_cmd::Command;
use predicates::prelude::*;
use std::fs;
use tempfile::tempdir;

fn write_test_inputs() -> (
    tempfile::TempDir,
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let dir = tempdir().unwrap();
    let ranks = dir.path().join("test.rnk");
    let gmt = dir.path().join("test.gmt");
    let output = dir.path().join("out.tsv");

    fs::write(&ranks, "g1\t2.0\ng2\t1.0\ng3\t-1.0\ng4\t-2.0\n").unwrap();
    fs::write(&gmt, "PW_A\tdesc\tg1\tg2\nPW_B\tdesc\tg3\tg4\n").unwrap();

    (dir, ranks, gmt, output)
}

fn cli_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rsfgsea"))
}

fn plot_cli_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rsfgsea-plot-enrichment"))
}

fn plot_table_cli_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rsfgsea-plot-gsea-table"))
}

#[test]
fn cli_simple_mode_writes_results() {
    let (_dir, ranks, gmt, output) = write_test_inputs();

    cli_bin()
        .args([
            "--mode",
            "simple",
            "--nPermSimple",
            "100",
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .assert()
        .success();

    let content = fs::read_to_string(output).unwrap();
    assert!(content.contains("pathway\tsize\tes\tnes\tpval\tpadj\tlog2err\tleading_edge"));
    assert!(content.contains("PW_A"));
}

#[test]
fn cli_blitz_mode_writes_results() {
    let (_dir, ranks, gmt, output) = write_test_inputs();

    cli_bin()
        .args([
            "--mode",
            "blitz",
            "--nPermSimple",
            "64",
            "--blitz-anchors",
            "4",
            "--blitz-signature-cache",
            "--minSize",
            "1",
            "--maxSize",
            "4",
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .assert()
        .success();

    let content = fs::read_to_string(output).unwrap();
    assert!(content.contains("pathway\tsize\tes\tnes\tpval\tpadj\tlog2err\tleading_edge"));
    assert!(content.contains("PW_A"));
    assert!(
        content
            .lines()
            .skip(1)
            .all(|line| line.split('\t').nth(6) == Some("NA"))
    );
}

#[test]
fn cli_blitz_mode_rejects_incompatible_options() {
    let (_dir, ranks, gmt, output) = write_test_inputs();

    cli_bin()
        .args([
            "--mode",
            "blitz",
            "--scoreType",
            "pos",
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--mode blitz supports only --scoreType std",
        ));
}

#[test]
fn decor_cli_builds_cache_then_reuses_it() {
    let dir = tempdir().unwrap();
    let ranks = "tests/data/decor_ranks.rnk";
    let gmt = "tests/data/decor_pathways.gmt";
    let expression = "tests/data/decor_expression.tsv";
    let cache = dir.path().join("decor-cache.tsv");
    let output = dir.path().join("decor.tsv");

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "100",
            "--seed",
            "42",
            "--ranks",
            ranks,
            "--gmt",
            gmt,
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            expression,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Decor cache built"))
        .stdout(predicate::str::contains("Decor preset=balanced"))
        .stdout(predicate::str::contains(
            "weight_formula=threshold-rational, alpha=60, threshold_tau=0.04",
        ));

    assert!(cache.exists());
    let first = fs::read_to_string(&output).unwrap();
    assert!(first.contains("PW_REDUNDANT"));

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "100",
            "--seed",
            "42",
            "--ranks",
            ranks,
            "--gmt",
            gmt,
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Reusing compatible decor cache"));
}

#[test]
fn decor_cli_runs_selected_weight_formulas_on_tiny_fixture() {
    for formula in ["raw-rational", "exp-scaled", "threshold-rational"] {
        let dir = tempdir().unwrap();
        let cache = dir.path().join("decor-cache.tsv");
        let output = dir.path().join("decor.tsv");

        cli_bin()
            .args([
                "--method",
                "decor",
                "--mode",
                "simple",
                "--nperm",
                "32",
                "--seed",
                "42",
                "--ranks",
                "tests/data/decor_ranks.rnk",
                "--gmt",
                "tests/data/decor_pathways.gmt",
                "--output",
                output.to_str().unwrap(),
                "--decor-cache",
                cache.to_str().unwrap(),
                "--decor-expression",
                "tests/data/decor_expression.tsv",
                "--decor-weight-formula",
                formula,
            ])
            .assert()
            .success()
            .stdout(predicate::str::contains(format!(
                "Decor effective preset: weight_formula={formula}"
            )));

        let content = fs::read_to_string(output).unwrap();
        assert!(content.contains("PW_REDUNDANT"));
    }
}

#[test]
fn decor_cli_stringency_autoswitches_to_calibrated_preset() {
    let dir = tempdir().unwrap();
    let cache = dir.path().join("decor-cache.tsv");
    let output = dir.path().join("decor.tsv");

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "32",
            "--seed",
            "42",
            "--ranks",
            "tests/data/decor_ranks.rnk",
            "--gmt",
            "tests/data/decor_pathways.gmt",
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            "tests/data/decor_expression.tsv",
            "--decor-stringency",
            "75",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Decor stringency=75 resolved to preset=specific",
        ))
        .stdout(predicate::str::contains("Decor preset=specific"))
        .stdout(predicate::str::contains(
            "weight_formula=threshold-rational, alpha=65, threshold_tau=0.05",
        ));

    let content = fs::read_to_string(output).unwrap();
    assert!(content.contains("PW_REDUNDANT"));
}

#[test]
fn decor_cli_rejects_preset_and_stringency_together() {
    let (_dir, ranks, gmt, output) = write_test_inputs();

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "32",
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            "cache.tsv",
            "--decor-preset",
            "balanced",
            "--decor-stringency",
            "50",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Use either --decor-preset or --decor-stringency, not both",
        ));
}

#[test]
fn decor_cli_does_not_expose_null_selection() {
    let dir = tempdir().unwrap();
    let cache = dir.path().join("decor-cache.tsv");
    let output = dir.path().join("decor.tsv");

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "32",
            "--seed",
            "42",
            "--ranks",
            "tests/data/decor_ranks.rnk",
            "--gmt",
            "tests/data/decor_pathways.gmt",
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            "tests/data/decor_expression.tsv",
            "--decor-null",
            "profile",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "unexpected argument '--decor-null'",
        ));
}

fn assert_tsv_snapshot(actual_path: &std::path::Path, expected_path: &str) {
    let actual = fs::read_to_string(actual_path)
        .unwrap()
        .replace("\r\n", "\n");
    let expected = fs::read_to_string(expected_path)
        .unwrap()
        .replace("\r\n", "\n");
    assert_eq!(actual, expected);
}

#[test]
fn synthetic_decor_simple_snapshot_preserves_permutation_profile_parity() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("decor.tsv");
    let cache = dir.path().join("decor-cache.tsv");

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "128",
            "--seed",
            "20260322",
            "--ranks",
            "tests/data/decor_ranks.rnk",
            "--gmt",
            "tests/data/decor_pathways.gmt",
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            "tests/data/decor_expression.tsv",
            "--minSize",
            "1",
            "--maxSize",
            "10",
        ])
        .assert()
        .success();

    assert_tsv_snapshot(
        &output,
        "tests/data/synthetic_decor_simple_seed20260322_nperm128_balanced.expected.tsv",
    );
}

fn synthetic_decor_output_with_threads(thread_count: &str) -> String {
    let dir = tempdir().unwrap();
    let output = dir.path().join("decor.tsv");
    let cache = dir.path().join("decor-cache.tsv");

    cli_bin()
        .env("RAYON_NUM_THREADS", thread_count)
        .args([
            "--method",
            "decor",
            "--mode",
            "simple",
            "--nperm",
            "128",
            "--seed",
            "20260322",
            "--ranks",
            "tests/data/decor_ranks.rnk",
            "--gmt",
            "tests/data/decor_pathways.gmt",
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            "tests/data/decor_expression.tsv",
            "--minSize",
            "1",
            "--maxSize",
            "10",
        ])
        .assert()
        .success();

    fs::read_to_string(output).unwrap().replace("\r\n", "\n")
}

#[test]
fn synthetic_decor_simple_snapshot_is_thread_count_independent() {
    let one_thread = synthetic_decor_output_with_threads("1");
    let four_threads = synthetic_decor_output_with_threads("4");
    assert_eq!(one_thread, four_threads);
}

#[test]
fn decor_cli_multilevel_runs() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("decor.tsv");
    let cache = dir.path().join("decor-cache.tsv");

    cli_bin()
        .args([
            "--method",
            "decor",
            "--mode",
            "multilevel",
            "--ranks",
            "tests/data/decor_ranks.rnk",
            "--gmt",
            "tests/data/decor_pathways.gmt",
            "--output",
            output.to_str().unwrap(),
            "--decor-cache",
            cache.to_str().unwrap(),
            "--decor-expression",
            "tests/data/decor_expression.tsv",
            "--nPermSimple",
            "32",
            "--sampleSize",
            "11",
        ])
        .assert()
        .success();

    let content = fs::read_to_string(output).unwrap();
    assert!(content.contains("PW_REDUNDANT"));
}

#[test]
fn cli_gpu_rejects_non_fgsea_mode_before_adapter_init() {
    let (_dir, ranks, gmt, output) = write_test_inputs();
    let expected_stderr = if cfg!(feature = "gpu") {
        "--gpu currently supports only --mode fgsea."
    } else {
        "--gpu requires building the CLI with --features gpu."
    };

    cli_bin()
        .args([
            "--gpu",
            "--mode",
            "simple",
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(expected_stderr));
}

#[test]
fn plot_cli_writes_png() {
    let (_dir, ranks, gmt, output) = write_test_inputs();
    let png = output.with_extension("png");

    plot_cli_bin()
        .args([
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--pathway",
            "PW_A",
            "--output",
            png.to_str().unwrap(),
            "--dpi",
            "300",
        ])
        .assert()
        .success();

    let bytes = fs::read(&png).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
}

#[test]
fn plot_cli_transparent_background_writes_rgba_png() {
    let (_dir, ranks, gmt, output) = write_test_inputs();
    let png = output.with_extension("transparent.png");

    plot_cli_bin()
        .args([
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--pathway",
            "PW_A",
            "--output",
            png.to_str().unwrap(),
            "--transparent-background",
        ])
        .assert()
        .success();

    let data = fs::read(&png).unwrap();
    assert!(data.starts_with(&[0x89, b'P', b'N', b'G']));
    assert_eq!(data[25], 6);
}

#[test]
fn plot_cli_dpi_controls_pixel_dimensions() {
    let (_dir, ranks, gmt, output) = write_test_inputs();
    let png = output.with_extension("png");

    plot_cli_bin()
        .args([
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--pathway",
            "PW_A",
            "--output",
            png.to_str().unwrap(),
            "--width-in",
            "1.2",
            "--height-in",
            "1.0",
            "--dpi",
            "300",
        ])
        .assert()
        .success();

    let bytes = fs::read(&png).unwrap();
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!(width, 360);
    assert_eq!(height, 300);
}

#[test]
fn plot_table_cli_writes_png() {
    let (_dir, ranks, gmt, output) = write_test_inputs();
    let png = output.with_extension("table.png");

    plot_table_cli_bin()
        .args([
            "--ranks",
            ranks.to_str().unwrap(),
            "--gmt",
            gmt.to_str().unwrap(),
            "--pathway",
            "PW_A",
            "PW_B",
            "--output",
            png.to_str().unwrap(),
            "--dpi",
            "300",
            "--nPermSimple",
            "100",
        ])
        .assert()
        .success();

    let bytes = fs::read(&png).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert!(
        width >= 1680,
        "expected table plot width >= 1680 px, got {width}"
    );
    assert!(
        height >= 200,
        "expected table plot height >= 200 px, got {height}"
    );
    assert!(width > height, "expected table plot to be wider than tall");
}

#[test]
fn test_default_mode_refines_p_values_below_the_simple_limit() {
    let dir = tempfile::tempdir().unwrap();
    let ranks = dir.path().join("ranks.rnk");
    let gmt = dir.path().join("sets.gmt");
    let rows: String = (0..500)
        .map(|i| format!("G{i}\t{}\n", 250.5 - f64::from(i)))
        .collect();
    std::fs::write(&ranks, rows).unwrap();
    let genes: Vec<String> = (0..20).map(|i| format!("G{i}")).collect();
    std::fs::write(&gmt, format!("top\tna\t{}\n", genes.join("\t"))).unwrap();

    let p_value = |extra: &[&str]| -> f64 {
        let output = dir.path().join("out.tsv");
        Command::new(env!("CARGO_BIN_EXE_rsfgsea"))
            .arg("--ranks")
            .arg(&ranks)
            .arg("--gmt")
            .arg(&gmt)
            .arg("--output")
            .arg(&output)
            .args(["--seed", "1", "-n", "200"])
            .args(extra)
            .assert()
            .success();
        let table = std::fs::read_to_string(output).unwrap();
        let row = table.lines().nth(1).unwrap();
        row.split('\t').nth(4).unwrap().parse().unwrap()
    };
    assert!(p_value(&[]) < 1e-10);
    for simple in [&["--mode", "simple"][..], &["--nperm", "200"][..]] {
        assert!(p_value(simple) > 1.0 / 201.0 - 1e-12);
    }
}
