//! Zero-dependency miniSEED v2 reader (Steim-1, Steim-2, Int16/32, Float32/64) and
//! InSight SEIS 3-pendulum `(02.BHU, 02.BHV, 02.BHW) -> (Z, N, E)` physical velocity rotator.

#[derive(Clone, Debug)]
pub struct MseedRecord {
    pub network: [u8; 2],
    pub station: [u8; 5],
    pub location: [u8; 2],
    pub channel: [u8; 3],
    /// Start timestamp in microseconds since 1970-01-01T00:00:00Z.
    pub start_us: i64,
    pub sample_rate: f64,
    pub samples: Vec<f32>,
}

/// Converts `(year, day_of_year 1..=366)` into days since 1970-01-01.
fn days_since_unix_epoch(year: i32, doy: i32) -> i64 {
    // Howard Hinnant civil-from-days inverse for Jan 1 of `year`, plus `doy - 1`.
    let y = year - 1; // Jan 1 -> m = 1 -> y -= 1
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as i64;
    let doy_jan1 = (153 * 10 + 2) / 5; // m = 1 -> m + 9 = 10 -> 306
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy_jan1;
    let jan1_days = era as i64 * 146097 + doe - 719468;
    jan1_days + (doy as i64 - 1)
}

#[inline(always)]
fn sext(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

#[inline(always)]
fn r_u16(b: &[u8], at: usize, be: bool) -> u16 {
    let arr = [b[at], b[at + 1]];
    if be {
        u16::from_be_bytes(arr)
    } else {
        u16::from_le_bytes(arr)
    }
}

#[inline(always)]
fn r_i16(b: &[u8], at: usize, be: bool) -> i16 {
    r_u16(b, at, be) as i16
}

#[inline(always)]
fn r_u32(b: &[u8], at: usize, be: bool) -> u32 {
    let arr = [b[at], b[at + 1], b[at + 2], b[at + 3]];
    if be {
        u32::from_be_bytes(arr)
    } else {
        u32::from_le_bytes(arr)
    }
}

#[inline(always)]
fn r_i32(b: &[u8], at: usize, be: bool) -> i32 {
    r_u32(b, at, be) as i32
}

/// Parses all valid miniSEED v2 records in `bytes`, calling `on_rec` on each decoded record.
pub fn parse_records(bytes: &[u8], mut on_rec: impl FnMut(MseedRecord)) -> Result<usize, String> {
    let mut pos = 0usize;
    let mut decoded_records = 0usize;

    while pos + 64 <= bytes.len() {
        let ind = bytes[pos + 6];
        if !matches!(ind, b'D' | b'R' | b'Q' | b'M') {
            pos += 64;
            continue;
        }
        let year_be = u16::from_be_bytes([bytes[pos + 20], bytes[pos + 21]]);
        let year_le = u16::from_le_bytes([bytes[pos + 20], bytes[pos + 21]]);
        let hdr_be = if (1950..=2050).contains(&year_be) {
            true
        } else if (1950..=2050).contains(&year_le) {
            false
        } else {
            pos += 64;
            continue;
        };

        let year = r_u16(bytes, pos + 20, hdr_be) as i32;
        let doy = r_u16(bytes, pos + 22, hdr_be) as i32;
        let hour = bytes[pos + 24] as i64;
        let min = bytes[pos + 25] as i64;
        let sec = bytes[pos + 26] as i64;
        let frac_100us = r_u16(bytes, pos + 28, hdr_be) as i64;
        let nsamp = r_u16(bytes, pos + 30, hdr_be) as usize;
        let srfact = r_i16(bytes, pos + 32, hdr_be) as f64;
        let srmult = r_i16(bytes, pos + 34, hdr_be) as f64;
        let act_flags = bytes[pos + 36];
        let n_blkt = bytes[pos + 39] as usize;
        let time_corr = r_i32(bytes, pos + 40, hdr_be) as i64;
        let data_off = r_u16(bytes, pos + 44, hdr_be) as usize;
        let mut blkt_off = r_u16(bytes, pos + 46, hdr_be) as usize;

        let rate = match (srfact > 0.0, srmult > 0.0) {
            (true, true) => srfact * srmult,
            (true, false) if srmult < 0.0 => -srfact / srmult,
            (false, true) if srfact < 0.0 => -srmult / srfact,
            (false, false) if srfact < 0.0 && srmult < 0.0 => 1.0 / (srfact * srmult),
            _ => 0.0,
        };

        // Walk blockettes for Blockette 1000 (encoding, word order, record length) and 1001 (microseconds).
        let mut encoding = 11u8;
        let mut data_be = true;
        let mut rec_len = 512usize;
        let mut extra_usec = 0i64;
        let mut seen = 0usize;
        while blkt_off >= 48 && pos + blkt_off + 4 <= bytes.len() && seen < n_blkt.max(4) {
            let btype = r_u16(bytes, pos + blkt_off, hdr_be);
            let bnext = r_u16(bytes, pos + blkt_off + 2, hdr_be) as usize;
            if btype == 1000 && pos + blkt_off + 8 <= bytes.len() {
                encoding = bytes[pos + blkt_off + 4];
                data_be = bytes[pos + blkt_off + 5] != 0;
                let exp = bytes[pos + blkt_off + 6];
                if (8..=20).contains(&exp) {
                    rec_len = 1usize << exp;
                }
            } else if btype == 1001 && pos + blkt_off + 8 <= bytes.len() {
                extra_usec = (bytes[pos + blkt_off + 5] as i8) as i64;
            }
            seen += 1;
            if bnext == 0 || bnext <= blkt_off {
                break;
            }
            blkt_off = bnext;
        }

        if pos + rec_len > bytes.len() {
            break;
        }
        let rec = &bytes[pos..pos + rec_len];
        pos += rec_len;

        if nsamp == 0 || rate <= 0.0 || data_off >= rec_len {
            continue;
        }

        let mut start_us = days_since_unix_epoch(year, doy) * 86_400_000_000
            + (hour * 3600 + min * 60 + sec) * 1_000_000
            + frac_100us * 100
            + extra_usec;
        if (act_flags & 0x02) == 0 && time_corr != 0 {
            start_us += time_corr * 100;
        }

        let payload = &rec[data_off..];
        let samples = match encoding {
            10 => decode_steim(payload, nsamp, data_be, false)?,
            11 => decode_steim(payload, nsamp, data_be, true)?,
            1 => payload
                .chunks_exact(2)
                .take(nsamp)
                .map(|c| {
                    (if data_be {
                        i16::from_be_bytes([c[0], c[1]])
                    } else {
                        i16::from_le_bytes([c[0], c[1]])
                    }) as f32
                })
                .collect(),
            3 => payload
                .chunks_exact(4)
                .take(nsamp)
                .map(|c| {
                    (if data_be {
                        i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    }) as f32
                })
                .collect(),
            4 => payload
                .chunks_exact(4)
                .take(nsamp)
                .map(|c| {
                    let bits = if data_be {
                        u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    };
                    f32::from_bits(bits)
                })
                .collect(),
            5 => payload
                .chunks_exact(8)
                .take(nsamp)
                .map(|c| {
                    let arr: [u8; 8] = c.try_into().unwrap();
                    (if data_be {
                        f64::from_be_bytes(arr)
                    } else {
                        f64::from_le_bytes(arr)
                    }) as f32
                })
                .collect(),
            other => return Err(format!("unsupported miniSEED data encoding {other}")),
        };

        let mut station = [b' '; 5];
        station.copy_from_slice(&rec[8..13]);
        let mut location = [b' '; 2];
        location.copy_from_slice(&rec[13..15]);
        let mut channel = [b' '; 3];
        channel.copy_from_slice(&rec[15..18]);
        let mut network = [b' '; 2];
        network.copy_from_slice(&rec[18..20]);

        on_rec(MseedRecord {
            network,
            station,
            location,
            channel,
            start_us,
            sample_rate: rate,
            samples,
        });
        decoded_records += 1;
    }

    Ok(decoded_records)
}

fn decode_steim(payload: &[u8], nsamp: usize, be: bool, steim2: bool) -> Result<Vec<f32>, String> {
    if payload.len() < 64 {
        return Err("Steim payload shorter than one 64-byte frame".to_string());
    }
    let x0 = r_i32(payload, 4, be);
    let _xn = r_i32(payload, 8, be);
    let mut out = Vec::with_capacity(nsamp);
    let mut cur = x0;
    let mut first_diff = true;

    #[inline(always)]
    fn push(
        out: &mut Vec<f32>,
        nsamp: usize,
        x0: i32,
        cur: &mut i32,
        first_diff: &mut bool,
        d: i32,
    ) {
        if out.len() >= nsamp {
            return;
        }
        if *first_diff {
            // d_0 connects the previous record's last sample to x0; sample[0] IS x0.
            out.push(x0 as f32);
            *first_diff = false;
        } else {
            *cur = cur.wrapping_add(d);
            out.push(*cur as f32);
        }
    }

    for (f_idx, frame) in payload.chunks_exact(64).enumerate() {
        if out.len() >= nsamp {
            break;
        }
        let ctrl = r_u32(frame, 0, be);
        let first_word = if f_idx == 0 { 3 } else { 1 };
        for k in first_word..16 {
            if out.len() >= nsamp {
                break;
            }
            let nib = (ctrl >> (30 - 2 * k)) & 0x3;
            if nib == 0 {
                continue;
            }
            let w = r_u32(frame, k * 4, be);
            if nib == 1 {
                push(
                    &mut out,
                    nsamp,
                    x0,
                    &mut cur,
                    &mut first_diff,
                    ((w >> 24) as u8 as i8) as i32,
                );
                push(
                    &mut out,
                    nsamp,
                    x0,
                    &mut cur,
                    &mut first_diff,
                    ((w >> 16) as u8 as i8) as i32,
                );
                push(
                    &mut out,
                    nsamp,
                    x0,
                    &mut cur,
                    &mut first_diff,
                    ((w >> 8) as u8 as i8) as i32,
                );
                push(
                    &mut out,
                    nsamp,
                    x0,
                    &mut cur,
                    &mut first_diff,
                    (w as u8 as i8) as i32,
                );
            } else if !steim2 {
                if nib == 2 {
                    push(
                        &mut out,
                        nsamp,
                        x0,
                        &mut cur,
                        &mut first_diff,
                        ((w >> 16) as u16 as i16) as i32,
                    );
                    push(
                        &mut out,
                        nsamp,
                        x0,
                        &mut cur,
                        &mut first_diff,
                        (w as u16 as i16) as i32,
                    );
                } else {
                    push(&mut out, nsamp, x0, &mut cur, &mut first_diff, w as i32);
                }
            } else if nib == 2 {
                match (w >> 30) & 0x3 {
                    1 => push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 30)),
                    2 => {
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 15, 15),
                        );
                        push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 15));
                    }
                    3 => {
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 20, 10),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 10, 10),
                        );
                        push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 10));
                    }
                    _ => {}
                }
            } else {
                match (w >> 30) & 0x3 {
                    0 => {
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 24, 6),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 18, 6),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 12, 6),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 6, 6),
                        );
                        push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 6));
                    }
                    1 => {
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 25, 5),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 20, 5),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 15, 5),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 10, 5),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 5, 5),
                        );
                        push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 5));
                    }
                    2 => {
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 24, 4),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 20, 4),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 16, 4),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 12, 4),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 8, 4),
                        );
                        push(
                            &mut out,
                            nsamp,
                            x0,
                            &mut cur,
                            &mut first_diff,
                            sext(w >> 4, 4),
                        );
                        push(&mut out, nsamp, x0, &mut cur, &mut first_diff, sext(w, 4));
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(out)
}

/// Calibrated 3-component `XB.ELYSE` 20 Hz velocity trace chunk (`nm/s`) plus per-sample validity & glitch telemetry.
pub struct SeisChunk {
    /// Start timestamp in microseconds since Unix epoch, aligned to an exact 50,000 us (20 Hz) grid.
    pub start_us: i64,
    /// Vertical ground velocity (`+Up`, in `nm/s`).
    pub z: Vec<f32>,
    /// North ground velocity (`+North`, in `nm/s`).
    pub n: Vec<f32>,
    /// East ground velocity (`+East`, in `nm/s`).
    pub e: Vec<f32>,
    /// Fraction `[0.0, 1.0]` of local energy concentrated on a single raw `U/V/W` pendulum (`>0.82` = thermal "donk" glitch).
    pub uvw_max_frac: Vec<f32>,
    /// `true` where all three `02.BHU`, `02.BHV`, and `02.BHW` channels have live telemetry.
    pub valid: Vec<bool>,
}

/// Exact inverse rotation matrix `M^{-1}` and sensitivities for `XB.ELYSE.02.BH{U,V,W}` -> `(Z, N, E)` in `nm/s`.
///
/// From EarthScope FDSN station metadata:
/// - `02.BHU`: azimuth = `135.1 deg`, dip = `-29.4 deg`, scale = `8.62622e10 counts/(m/s)`
/// - `02.BHV`: azimuth = `15.0 deg`,  dip = `-29.2 deg`, scale = `9.04503e10 counts/(m/s)`
/// - `02.BHW`: azimuth = `255.0 deg`, dip = `-29.7 deg`, scale = `8.65494e10 counts/(m/s)`
pub fn seis_uvw_to_zne_matrix() -> ([[f64; 3]; 3], [f64; 3]) {
    let deg = std::f64::consts::PI / 180.0;
    let axes = [
        (135.1 * deg, -29.4 * deg, 8.62622e10),
        (15.0 * deg, -29.2 * deg, 9.04503e10),
        (255.0 * deg, -29.7 * deg, 8.65494e10),
    ];
    // Row k of M projects [Z (+Up), N (+North), E (+East)] onto sensor k:
    // SEED dip is positive downward, so +Up component is `-sin(dip)`.
    let mut m = [[0.0f64; 3]; 3];
    let mut scales_nms = [0.0f64; 3];
    for (k, &(az, dip, scale_ms)) in axes.iter().enumerate() {
        m[k] = [-dip.sin(), dip.cos() * az.cos(), dip.cos() * az.sin()];
        // 1 m/s = 1e9 nm/s -> counts per (nm/s) = scale_ms * 1e-9
        scales_nms[k] = 1e9 / scale_ms;
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ],
    ];
    (inv, scales_nms)
}

/// Decodes a 3-component `XB.ELYSE` 20 Hz miniSEED byte buffer into a time-aligned `SeisChunk`.
pub fn load_seis_chunk(bytes: &[u8]) -> Result<Option<SeisChunk>, String> {
    const DT_US: i64 = 50_000; // 20.0 Hz
    let mut recs_u = Vec::new();
    let mut recs_v = Vec::new();
    let mut recs_w = Vec::new();
    let mut min_tick = i64::MAX;
    let mut max_tick = i64::MIN;

    parse_records(bytes, |rec| {
        if (rec.sample_rate - 20.0).abs() > 0.05 || rec.samples.is_empty() {
            return;
        }
        let t0 = (rec.start_us + DT_US / 2).div_euclid(DT_US);
        let t1 = t0 + rec.samples.len() as i64;
        match &rec.channel {
            b"BHU" => {
                min_tick = min_tick.min(t0);
                max_tick = max_tick.max(t1);
                recs_u.push((t0, rec.samples));
            }
            b"BHV" => {
                min_tick = min_tick.min(t0);
                max_tick = max_tick.max(t1);
                recs_v.push((t0, rec.samples));
            }
            b"BHW" => {
                min_tick = min_tick.min(t0);
                max_tick = max_tick.max(t1);
                recs_w.push((t0, rec.samples));
            }
            _ => {}
        }
    })?;

    if min_tick >= max_tick || (max_tick - min_tick) > 100_000_000 {
        return Ok(None);
    }
    let len = (max_tick - min_tick) as usize;
    let mut u = vec![f32::NAN; len];
    let mut v = vec![f32::NAN; len];
    let mut w = vec![f32::NAN; len];

    for (dst, list) in [(&mut u, &recs_u), (&mut v, &recs_v), (&mut w, &recs_w)] {
        for (t0, samps) in list {
            let off = (*t0 - min_tick) as usize;
            let end = (off + samps.len()).min(dst.len());
            dst[off..end].copy_from_slice(&samps[..end - off]);
        }
    }

    let (inv, scales) = seis_uvw_to_zne_matrix();
    let mut z = vec![0.0f32; len];
    let mut n = vec![0.0f32; len];
    let mut e = vec![0.0f32; len];
    let mut valid = vec![false; len];

    // Remove brief per-record DC offset via 40-second high-pass first-difference leaky integrator
    // before computing single-pendulum glitch dominance!
    let mut hp_u = 0.0f64;
    let mut hp_v = 0.0f64;
    let mut hp_w = 0.0f64;
    let mut prev_u = 0.0f64;
    let mut prev_v = 0.0f64;
    let mut prev_w = 0.0f64;
    let mut had_prev = false;
    let alpha = 0.996f64; // ~12.5s corner at 20 Hz for glitch energy tracking
    let mut uvw_max_frac = vec![0.34f32; len];

    // Short 2-second (40-sample) smoothed energy on U, V, W to catch 1-axis SEIS thermal "donks"
    let mut eu = 0.0f64;
    let mut ev = 0.0f64;
    let mut ew = 0.0f64;
    let beta = 0.95f64;

    for i in 0..len {
        let (ru, rv, rw) = (u[i], v[i], w[i]);
        if ru.is_finite() && rv.is_finite() && rw.is_finite() {
            let cu = ru as f64 * scales[0];
            let cv = rv as f64 * scales[1];
            let cw = rw as f64 * scales[2];
            z[i] = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2] * cw) as f32;
            n[i] = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2] * cw) as f32;
            e[i] = (inv[2][0] * cu + inv[2][1] * cv + inv[2][2] * cw) as f32;
            valid[i] = true;

            if had_prev {
                hp_u = alpha * (hp_u + cu - prev_u);
                hp_v = alpha * (hp_v + cv - prev_v);
                hp_w = alpha * (hp_w + cw - prev_w);
            } else {
                hp_u = 0.0;
                hp_v = 0.0;
                hp_w = 0.0;
                had_prev = true;
            }
            prev_u = cu;
            prev_v = cv;
            prev_w = cw;

            eu = beta * eu + (1.0 - beta) * (hp_u * hp_u);
            ev = beta * ev + (1.0 - beta) * (hp_v * hp_v);
            ew = beta * ew + (1.0 - beta) * (hp_w * hp_w);
            let tot = eu + ev + ew;
            if tot > 1e-12 {
                uvw_max_frac[i] = (eu.max(ev).max(ew) / tot) as f32;
            }
        } else {
            had_prev = false;
            eu = 0.0;
            ev = 0.0;
            ew = 0.0;
        }
    }

    Ok(Some(SeisChunk {
        start_us: min_tick * DT_US,
        z,
        n,
        e,
        uvw_max_frac,
        valid,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_matrix_inverts_cleanly() {
        let (inv, scales) = seis_uvw_to_zne_matrix();
        assert!(scales[0] > 0.01 && scales[0] < 0.02);
        // Pure +Z motion of 10 nm/s gives U = -sin(-29.4)*10, V = -sin(-29.2)*10, W = -sin(-29.7)*10
        let deg = std::f64::consts::PI / 180.0;
        let (u, v, w) = (
            -(-29.4 * deg).sin() * 10.0,
            -(-29.2 * deg).sin() * 10.0,
            -(-29.7 * deg).sin() * 10.0,
        );
        let z = inv[0][0] * u + inv[0][1] * v + inv[0][2] * w;
        let n = inv[1][0] * u + inv[1][1] * v + inv[1][2] * w;
        let e = inv[2][0] * u + inv[2][1] * v + inv[2][2] * w;
        assert!((z - 10.0).abs() < 1e-9);
        assert!(n.abs() < 1e-9);
        assert!(e.abs() < 1e-9);
    }

    #[test]
    fn unix_days_leap_years_match() {
        assert_eq!(days_since_unix_epoch(1970, 1), 0);
        assert_eq!(days_since_unix_epoch(2019, 143), 18039); // 2019-05-23 (Sol 173)
        assert_eq!(days_since_unix_epoch(2020, 60), 18321); // 2020-02-29 leap day
        assert_eq!(days_since_unix_epoch(2020, 61), 18322); // 2020-03-01
    }
}
