// Rust guideline compliant 2026-02-21

//! Minimal standalone `lcars-say` CLI for the embedded LCARS Piper TTS engine.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

use piper_lcars::{SynthesisOptions, Synthesizer, collapse_complex_text, expand_text};

const USAGE: &str = "\
lcars-say — minimal embedded LCARS Piper TTS

USAGE:
    lcars-say [OPTIONS] [TEXT...]
    lcars-say --from-file <PATH> [OPTIONS]
    echo \"Working.\" | lcars-say [OPTIONS]

OPTIONS:
    -o, -f, --output-file <PATH>   Write WAV to PATH ('-' for stdout; default: out.wav)
    --output-raw                   Write raw 16-bit LE mono PCM to stdout
    --from-file, --fromfile <PATH> Read input text from PATH
    --expand-text, -expandtext     Expand dates, times, ordinals, currency, and numbers
    --collapse-complex-text        Collapse GUIDs, hashes, URLs, paths, and code blocks
    --speed <FLOAT>                Playback speed multiplier (default: 0.85)
    --volume <FLOAT>               Output volume gain multiplier (default: 1.2)
    --length-scale <FLOAT>         Piper length scale (sets speed = 1 / length-scale)
    --noise-scale <FLOAT>          Acoustic noise scale override (0.0 = deterministic)
    --noise-w <FLOAT>              Duration noise scale override
    --seed <U64>                   Deterministic RNG seed (default: 0)
    --sentence-silence <SECONDS>   Silence gap between sentences (default: 0.2)
    --phonemes                     Print processed IPA phonemes and exit
    --dry-run                      Print preprocessed text and exit without synthesis
    -h, --help                     Print help
    -V, --version                  Print version";

#[derive(Debug)]
enum OutputMode {
    Wav(Option<String>),
    RawPcm,
    Phonemes,
    DryRun,
}

#[derive(Debug)]
struct CliArgs {
    mode: OutputMode,
    from_file: Option<String>,
    expand_text: bool,
    collapse_complex_text: bool,
    options: SynthesisOptions,
    text_parts: Vec<String>,
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut cli = CliArgs {
        mode: OutputMode::Wav(None),
        from_file: None,
        expand_text: false,
        collapse_complex_text: false,
        options: SynthesisOptions::default(),
        text_parts: Vec::new(),
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("lcars-say {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "-o" | "-f" | "--output-file" | "--output_file" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing path after {arg}"))?;
                cli.mode = OutputMode::Wav(Some(val));
            }
            "--from-file" | "--fromfile" | "-fromfile" | "--from_file" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing path after {arg}"))?;
                cli.from_file = Some(val);
            }
            "--expand-text" | "-expandtext" | "--expandtext" | "--expand_text" => {
                cli.expand_text = true;
            }
            "--collapse-complex-text"
            | "-collapsecomplextext"
            | "--collapsecomplextext"
            | "--collapse_complex_text" => {
                cli.collapse_complex_text = true;
            }
            "--output-raw" | "--output_raw" => {
                cli.mode = OutputMode::RawPcm;
            }
            "--phonemes" => {
                cli.mode = OutputMode::Phonemes;
            }
            "--dry-run" | "--dry_run" => {
                cli.mode = OutputMode::DryRun;
            }
            "--speed" => {
                cli.options.speed = next_f32(&mut args, "--speed")?;
            }
            "--volume" => {
                let val = next_f32(&mut args, "--volume")?;
                if val < 0.0 {
                    return Err("--volume must be non-negative".to_string());
                }
                cli.options.volume = val;
            }
            "--length-scale" | "--length_scale" => {
                let val = next_f32(&mut args, "--length-scale")?;
                if val <= 0.0 {
                    return Err("--length-scale must be positive".to_string());
                }
                cli.options.speed = 1.0 / val;
            }
            "--noise-scale" | "--noise_scale" => {
                cli.options.noise_scale = Some(next_f32(&mut args, "--noise-scale")?);
            }
            "--noise-w" | "--noise_w" => {
                cli.options.noise_w = Some(next_f32(&mut args, "--noise-w")?);
            }
            "--seed" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing integer after --seed".to_string())?;
                cli.options.seed = raw
                    .parse::<u64>()
                    .map_err(|err| format!("invalid --seed `{raw}`: {err}"))?;
            }
            "--sentence-silence" | "--sentence_silence" => {
                cli.options.sentence_silence_s = next_f32(&mut args, "--sentence-silence")?;
            }
            "--" => {
                cli.text_parts.extend(args);
                break;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(format!("unknown option `{other}` (use --help)"));
            }
            _ => cli.text_parts.push(arg),
        }
    }

    Ok(Some(cli))
}

fn next_f32(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<f32, String> {
    let raw = args
        .next()
        .ok_or_else(|| format!("missing float after {flag}"))?;
    raw.parse::<f32>()
        .map_err(|err| format!("invalid {flag} `{raw}`: {err}"))
}

fn read_input(cli: &CliArgs) -> io::Result<String> {
    if let Some(path) = &cli.from_file {
        return fs::read_to_string(path);
    }
    if !cli.text_parts.is_empty() {
        return Ok(cli.text_parts.join(" "));
    }
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(cli) = parse_args().map_err(io::Error::other)? else {
        return Ok(());
    };

    let mut text = read_input(&cli)?;
    // Always collapse complex machine tokens before expanding dates/numbers so
    // GUIDs, hashes, and URLs are never partially expanded into long digit strings.
    if cli.collapse_complex_text {
        text = collapse_complex_text(&text);
    }
    if cli.expand_text {
        text = expand_text(&text);
    }

    match &cli.mode {
        OutputMode::DryRun => {
            println!("{text}");
        }
        OutputMode::Phonemes => {
            let synth = Synthesizer::new()?;
            for line in synth.phonemes(&text) {
                println!("{line}");
            }
        }
        OutputMode::RawPcm => {
            let synth = Synthesizer::new()?;
            let audio = synth.synthesize(&text, &cli.options)?;
            let pcm = audio.to_pcm16_le();
            let mut out = io::stdout().lock();
            out.write_all(&pcm)?;
            out.flush()?;
        }
        OutputMode::Wav(output_file) => {
            let synth = Synthesizer::new()?;
            let audio = synth.synthesize(&text, &cli.options)?;
            let path = output_file.as_deref().unwrap_or("out.wav");
            if path == "-" {
                let mut out = io::stdout().lock();
                audio.write_wav(&mut out)?;
                out.flush()?;
            } else {
                let file = File::create(path)?;
                let mut writer = BufWriter::new(file);
                audio.write_wav(&mut writer)?;
                writer.flush()?;
            }
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("lcars-say: {err}");
            ExitCode::FAILURE
        }
    }
}
