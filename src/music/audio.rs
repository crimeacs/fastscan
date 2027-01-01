//! Decode tagged audio files into mono samples for the matcher.
use super::engine::resample;
use std::{fs, io, path::Path};
pub const RATE: u32 = 8000;
pub fn decode_audio(path: &Path) -> Result<(Vec<f32>, Option<String>, Option<String>), String> {
    use symphonia::core::{
        audio::SampleBuffer, codecs::*, errors::Error, formats::FormatOptions,
        io::MediaSourceStream, meta::*, probe::Hint,
    };
    let e = |x: Error| x.to_string();
    let mut hint = Hint::new();
    if let Some(x) = path.extension().and_then(|x| x.to_str()) {
        hint.with_extension(x);
    }
    let src = MediaSourceStream::new(
        Box::new(fs::File::open(path).map_err(|x| x.to_string())?),
        Default::default(),
    );
    let mut p = symphonia::default::get_probe()
        .format(
            &hint,
            src,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(e)?;
    let (mut title, mut artist) = (None, None);
    let mut tags = |m: &MetadataRevision| {
        for t in m.tags() {
            let v = t.value.to_string().trim_matches(['\0', ' ']).to_string();
            if v.is_empty() {
                continue;
            }
            match t.std_key {
                Some(StandardTagKey::TrackTitle) => title = Some(v),
                Some(StandardTagKey::Artist) => artist = Some(v),
                _ => {}
            }
        }
    };
    if let Some(m) = p.metadata.get()
        && let Some(r) = m.current()
    {
        tags(r);
    }
    if let Some(r) = p.format.metadata().current() {
        tags(r);
    }
    let tr = p
        .format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or("no audio track")?;
    let id = tr.id;
    let mut dec = symphonia::default::get_codecs()
        .make(&tr.codec_params, &DecoderOptions::default())
        .map_err(e)?;
    let (mut mono, mut rate) = (vec![], 0);
    loop {
        let pk = match p.format.next_packet() {
            Ok(x) => x,
            Err(Error::IoError(x)) if x.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(x) => return Err(e(x)),
        };
        if pk.track_id() != id {
            continue;
        }
        let a = match dec.decode(&pk) {
            Ok(a) => a,
            Err(Error::DecodeError(_)) => continue,
            Err(x) => return Err(e(x)),
        };
        let (spec, cap) = (*a.spec(), a.capacity());
        rate = spec.rate;
        let mut b = SampleBuffer::<f32>::new(cap as u64, spec);
        b.copy_interleaved_ref(a);
        let ch = spec.channels.count();
        mono.extend(
            b.samples()
                .chunks_exact(ch)
                .map(|c| c.iter().sum::<f32>() / ch as f32),
        );
    }
    if mono.is_empty() {
        return Err("no sound in file".into());
    }
    if !(1000..=768000).contains(&rate) {
        return Err("unsupported sample rate".into());
    }
    Ok((
        resample(&mono, rate as f64, RATE as f64, 16.),
        title,
        artist,
    ))
}
