// Rust guideline compliant 2026-02-21

//! Binary asset decoding (FP16/FP32 voice pack, compact `CMUdict`) and WAV output.

use std::collections::HashMap;
use std::io::Write;

use crate::error::Error;

/// Magic header for packed Piper voice files (`PLCV`).
const VOICE_MAGIC: [u8; 4] = *b"PLCV";

/// Magic header for packed `CMUdict` files (`PLCD`).
const DICT_MAGIC: [u8; 4] = *b"PLCD";

/// Current binary asset format version.
const FORMAT_VERSION: u16 = 1;

/// RIFF header fixed payload overhead in bytes (`WAVE` + `fmt ` chunk + `data` header).
const WAV_HEADER_SIZE: usize = 44;

/// Maximum signed 16-bit PCM amplitude used when scaling `[-1.0, 1.0]` samples.
const PCM16_SCALE: f32 = 32767.0;

/// Architectural metadata parsed from a packed voice header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VoiceHeader {
    pub(crate) sample_rate: u32,
    pub(crate) noise_scale: f32,
    pub(crate) length_scale: f32,
    pub(crate) noise_w: f32,
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) n_layers: usize,
    pub(crate) window: usize,
    pub(crate) n_ups: usize,
    pub(crate) n_resblocks: usize,
    pub(crate) resblock_type: u8,
}

/// Convolution geometry recovered from the source Piper ONNX graph.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ConvGeom {
    pub(crate) stride: usize,
    pub(crate) pad: usize,
    pub(crate) dilation: usize,
}

/// Decoded float tensor with its shape.
#[derive(Debug, Clone)]
pub(crate) struct TensorData {
    pub(crate) dims: Vec<usize>,
    pub(crate) data: Vec<f32>,
}

/// Complete unpacked voice payload ready for VITS initialization.
#[derive(Debug)]
pub(crate) struct VoiceAsset {
    pub(crate) header: VoiceHeader,
    pub(crate) phoneme_id_map: HashMap<String, Vec<i64>>,
    pub(crate) geometry: HashMap<String, ConvGeom>,
    pub(crate) tensors: HashMap<String, TensorData>,
}

/// Cursor over an uncompressed byte slice.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::invalid_asset("length overflow in asset"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| Error::invalid_asset("unexpected EOF in asset"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, Error> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, Error> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_string(&mut self, len: usize) -> Result<String, Error> {
        let b = self.take(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|err| Error::invalid_asset(format!("invalid UTF-8 in asset: {err}")))
    }
}

/// Decompresses a `PLCV` or `PLCD` envelope into its raw payload bytes.
fn inflate_envelope(bytes: &[u8], expected_magic: [u8; 4]) -> Result<Vec<u8>, Error> {
    if bytes.len() < 12 {
        return Err(Error::invalid_asset("asset shorter than 12-byte envelope"));
    }
    if bytes[0..4] != expected_magic {
        return Err(Error::invalid_asset("asset magic mismatch"));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FORMAT_VERSION {
        return Err(Error::invalid_asset(format!(
            "unsupported asset version {version}, expected {FORMAT_VERSION}"
        )));
    }
    let expected_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let payload = miniz_oxide::inflate::decompress_to_vec_with_limit(&bytes[12..], expected_len)
        .map_err(|err| Error::invalid_asset(format!("deflate decode failed: {err}")))?;
    if payload.len() != expected_len {
        return Err(Error::invalid_asset(format!(
            "inflated length {} does not match header {}",
            payload.len(),
            expected_len
        )));
    }
    Ok(payload)
}

/// Converts an IEEE-754 binary16 bit pattern to `f32`.
///
/// Handles normal numbers, subnormals, signed zero, infinity, and NaN without
/// external dependencies.
#[inline]
#[must_use]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal binary16 mantissa into binary32.
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        // Infinity or NaN.
        sign | (0xFF << 23) | (mant << 13)
    } else {
        // Re-bias exponent from binary16 bias (15) to binary32 bias (127).
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Parses a packed `PLCV` voice asset into headers, geometry, and float tensors.
pub(crate) fn decode_voice(bytes: &[u8]) -> Result<VoiceAsset, Error> {
    let raw = inflate_envelope(bytes, VOICE_MAGIC)?;
    let mut cur = Cursor::new(&raw);

    let sample_rate = cur.read_u32()?;
    let noise_scale = cur.read_f32()?;
    let length_scale = cur.read_f32()?;
    let noise_w = cur.read_f32()?;
    let hidden = usize::from(cur.read_u16()?);
    let heads = usize::from(cur.read_u16()?);
    let n_layers = usize::from(cur.read_u16()?);
    let window = usize::from(cur.read_u16()?);
    let n_ups = usize::from(cur.read_u16()?);
    let rb_packed = cur.read_u16()?;
    let n_resblocks = usize::from(rb_packed >> 2);
    let resblock_type = (rb_packed & 0b11) as u8;

    let header = VoiceHeader {
        sample_rate,
        noise_scale,
        length_scale,
        noise_w,
        hidden,
        heads,
        n_layers,
        window,
        n_ups,
        n_resblocks,
        resblock_type,
    };

    let map_len = usize::from(cur.read_u16()?);
    let mut phoneme_id_map = HashMap::with_capacity(map_len);
    for _ in 0..map_len {
        let sym_len = usize::from(cur.read_u8()?);
        let id_len = usize::from(cur.read_u8()?);
        let sym = cur.read_string(sym_len)?;
        let mut ids = Vec::with_capacity(id_len);
        for _ in 0..id_len {
            ids.push(i64::from(cur.read_i32()?));
        }
        phoneme_id_map.insert(sym, ids);
    }

    let geom_len = usize::from(cur.read_u16()?);
    let mut geometry = HashMap::with_capacity(geom_len);
    for _ in 0..geom_len {
        let name_len = usize::from(cur.read_u16()?);
        let name = cur.read_string(name_len)?;
        let _transpose = cur.read_u8()?;
        let stride = usize::from(cur.read_u16()?);
        let pad = usize::from(cur.read_u16()?);
        let dilation = usize::from(cur.read_u16()?);
        geometry.insert(
            name,
            ConvGeom {
                stride,
                pad,
                dilation,
            },
        );
    }

    let tensors = decode_tensors(&mut cur)?;

    Ok(VoiceAsset {
        header,
        phoneme_id_map,
        geometry,
        tensors,
    })
}

fn decode_tensors(cur: &mut Cursor<'_>) -> Result<HashMap<String, TensorData>, Error> {
    let tensor_len = usize::from(cur.read_u16()?);
    let mut tensors = HashMap::with_capacity(tensor_len);
    for _ in 0..tensor_len {
        let name_len = usize::from(cur.read_u16()?);
        let name = cur.read_string(name_len)?;
        let dtype = cur.read_u8()?;
        let rank = usize::from(cur.read_u8()?);
        let mut dims = Vec::with_capacity(rank);
        let mut count: usize = 1;
        for _ in 0..rank {
            let d = cur.read_u32()? as usize;
            count = count
                .checked_mul(d)
                .ok_or_else(|| Error::invalid_asset("tensor element count overflow"))?;
            dims.push(d);
        }
        let data = match dtype {
            0 => {
                let raw_f32 = cur.take(
                    count
                        .checked_mul(4)
                        .ok_or_else(|| Error::invalid_asset("f32 byte length overflow"))?,
                )?;
                raw_f32
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            1 => {
                let hi = cur.take(count)?;
                let lo = cur.take(count)?;
                let mut out = Vec::with_capacity(count);
                for (&h, &l) in hi.iter().zip(lo.iter()) {
                    out.push(f16_bits_to_f32(u16::from_le_bytes([l, h])));
                }
                out
            }
            other => {
                return Err(Error::invalid_asset(format!(
                    "unknown tensor dtype tag {other}"
                )));
            }
        };
        tensors.insert(name, TensorData { dims, data });
    }
    Ok(tensors)
}

/// Parses a packed `PLCD` front-coded `CMUdict` asset into sorted `(word, phones)` entries.
pub(crate) fn decode_cmudict(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, Error> {
    let raw = inflate_envelope(bytes, DICT_MAGIC)?;
    let mut cur = Cursor::new(&raw);
    let count = cur.read_u32()? as usize;
    let mut entries = Vec::with_capacity(count);
    let mut prev = Vec::<u8>::new();

    for _ in 0..count {
        let prefix = usize::from(cur.read_u8()?);
        let suffix_len = usize::from(cur.read_u8()?);
        let phones_len = usize::from(cur.read_u8()?);
        if prefix > prev.len() {
            return Err(Error::invalid_asset(
                "cmudict prefix length exceeds previous word",
            ));
        }
        let suffix = cur.take(suffix_len)?;
        let phones = cur.take(phones_len)?.to_vec();

        prev.truncate(prefix);
        prev.extend_from_slice(suffix);
        let word = String::from_utf8(prev.clone())
            .map_err(|err| Error::invalid_asset(format!("cmudict non-UTF-8 word: {err}")))?;
        entries.push((word, phones));
    }

    Ok(entries)
}

/// Quantizes `[-1.0, 1.0]` floating-point samples into little-endian signed 16-bit PCM.
#[must_use]
pub(crate) fn encode_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to [-1.0, 1.0] * 32767.0, strictly within i16 range"
        )]
        let pcm = (clamped * PCM16_SCALE).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

/// Writes mono 16-bit PCM WAV data to `writer`.
pub(crate) fn write_wav(
    samples: &[f32],
    sample_rate: u32,
    mut writer: impl Write,
) -> Result<(), Error> {
    let pcm = encode_pcm16_le(samples);
    let data_bytes = u32::try_from(pcm.len())
        .map_err(|_overflow| Error::synthesis("audio exceeds 4 GiB RIFF WAV limit"))?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| Error::synthesis("audio exceeds 4 GiB RIFF WAV limit"))?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| Error::synthesis("sample rate overflow"))?;

    let mut header = [0u8; WAV_HEADER_SIZE];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    header[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
    header[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    writer.write_all(&header)?;
    writer.write_all(&pcm)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decoder_handles_special_and_normal_values() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x3C00).to_bits(), 1.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0xBC00).to_bits(), (-1.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3800).to_bits(), 0.5f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x4000).to_bits(), 2.0f32.to_bits());
        // Smallest positive subnormal: 2^-24
        assert!((f16_bits_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn wav_writer_produces_valid_riff_header() {
        let mut out = Vec::new();
        write_wav(&[0.0, 1.0, -1.0], 22_050, &mut out).expect("writes wav");
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WAVE");
        assert_eq!(out.len(), WAV_HEADER_SIZE + 6);
    }
}
