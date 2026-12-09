//! Export matching expert matrices from two GGUFs for offline residual fitting.
use anyhow::{Context, Result, ensure};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::Tensor};
use serde_json::json;
use std::{fs::{self, File}, io::{BufWriter, Write}, path::Path};

fn write_expert(out: &Path, model: &Gguf, name: &str, expert: usize) -> Result<()> {
    let info = &model.tensors[name];
    let (cols, rows, experts) = (info.dims[0], info.dims[1], info.dims[2]);
    let whole = Tensor {
        ty: GgmlType::from_u32(info.ty)?,
        cols: cols as usize,
        rows: (rows * experts) as usize,
        data: model.bytes(info),
        scale: 1.0,
    };
    let t = whole.expert(expert, experts as usize);
    let mut row = vec![0.0f32; t.cols];
    let mut bytes = Vec::with_capacity(t.cols * 4);
    let mut writer = BufWriter::new(File::create(out)?);
    for i in 0..t.rows {
        t.row(i, &mut row);
        ensure!(row.iter().all(|v| v.is_finite()), "{name} expert {expert}, row {i}: nonfinite weight");
        bytes.clear();
        bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        writer.write_all(&bytes)?;
    }
    writer.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 5, "usage: export_expert_pairs IQ2 Q8 OUT LAYERS EXPERTS (comma-separated indices)");
    let control = Gguf::open(Path::new(&args[0]))?;
    let teacher = Gguf::open(Path::new(&args[1]))?;
    for model in [&control, &teacher] {
        ensure!(model.get("general.architecture")?.as_str() == Some("qwen4exp"), "expected a qwen4exp GGUF");
    }
    let vocab = |g: &Gguf| -> Result<Vec<String>> {
        g.get("tokenizer.ggml.tokens")?.as_arr().context("missing token array")?
            .iter().map(|token| token.as_str().map(str::to_owned).context("non-string vocabulary token")).collect()
    };
    ensure!(vocab(&control)? == vocab(&teacher)?, "GGUF vocabularies differ");
    let cfg = rusting_strata::config::ModelConfig::from_gguf(&control)?;
    let out = Path::new(&args[2]);
    let parse = |raw: &str| -> Result<Vec<usize>> {
        raw.split(',').map(|s| s.parse().context("invalid index")).collect()
    };
    let layers = parse(&args[3])?;
    let experts = parse(&args[4])?;
    fs::create_dir(out)?;
    let mut manifest = Vec::new();
    for layer in layers {
        ensure!(layer < cfg.n_layer, "layer {layer} outside main model");
        for projection in ["gate", "up", "down"] {
            let name = format!("blk.{layer}.ffn_{projection}_exps.weight");
            let a = control.tensors.get(&name).with_context(|| format!("base missing {name}"))?;
            let b = teacher.tensors.get(&name).with_context(|| format!("teacher missing {name}"))?;
            ensure!(a.dims == b.dims && a.dims.len() == 3, "{name}: incompatible geometry");
            for &expert in &experts {
                ensure!(expert < a.dims[2] as usize, "expert {expert} outside {name}");
                let stem = format!("{layer}-{projection}-{expert}");
                let base = format!("{stem}.base.f32");
                let target = format!("{stem}.teacher.f32");
                write_expert(&out.join(&base), &control, &name, expert)?;
                write_expert(&out.join(&target), &teacher, &name, expert)?;
                manifest.push(json!({
                    "layer": layer, "projection": projection, "expert": expert, "tensor": name,
                    "cols": a.dims[0], "rows": a.dims[1], "experts": a.dims[2],
                    "base": base, "teacher": target, "base_type": a.ty, "teacher_type": b.ty,
                    "base_row_bytes": GgmlType::from_u32(a.ty)?.row_bytes(a.dims[0]),
                    "teacher_row_bytes": GgmlType::from_u32(b.ty)?.row_bytes(b.dims[0]),
                }));
            }
        }
    }
    fs::write(out.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}
