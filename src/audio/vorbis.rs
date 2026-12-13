//! Duration of a complete, single logical Ogg Vorbis stream.
use super::{Error, Read, Seek, SeekFrom, map_eof};

pub(super) struct Stream {
    serial: [u8; 4],
    sequence: u32,
    channels: u16,
    rate: u32,
    max_samples: i64,
    granule: i64,
    continued: bool,
    // Prefixes checked after identification: comment, setup, first audio.
    prefixes: u8,
}

impl Stream {
    pub(super) fn start(hdr: &[u8; 27], id: &[u8; 30]) -> Result<Self, Error> {
        let channels = u16::from(id[11]);
        let rate = u32::from_le_bytes(id[12..16].try_into().unwrap());
        let (small, large) = (id[28] & 15, id[28] >> 4);
        if hdr[5] != 2
            || hdr[6..14] != [0; 8]
            || hdr[18..22] != [0; 4]
            || hdr[26] != 1
            || id[7..11] != [0; 4]
            || channels == 0
            || rate == 0
            || small < 6
            || large > 13
            || small > large
            || id[29] != 1
        {
            return Err(Error::Invalid(
                "invalid Vorbis identification header".into(),
            ));
        }
        Ok(Self {
            serial: hdr[14..18].try_into().unwrap(),
            sequence: 1,
            channels,
            rate,
            max_samples: 1 << (large - 1),
            granule: 0,
            continued: false,
            prefixes: 0,
        })
    }

    pub(super) fn page(
        &mut self,
        reader: &mut (impl Read + Seek),
        hdr: &[u8; 27],
        laces: &[u8],
        last: bool,
    ) -> Result<(), Error> {
        let flags = hdr[5];
        if hdr[14..18] != self.serial || flags & 2 != 0 {
            return Err(Error::Unsupported(
                "chained or multiplexed Ogg Vorbis".into(),
            ));
        }
        if hdr[18..22] != self.sequence.to_le_bytes()
            || flags & !5 != 0
            || (flags & 1 != 0) != self.continued
            || (flags & 4 != 0) != last
        {
            return Err(Error::Invalid(
                "incomplete or out-of-order Ogg Vorbis stream".into(),
            ));
        }
        self.sequence = self.sequence.wrapping_add(1);
        let mut skip = 0i64;
        let mut audio = 0;
        for &len in laces {
            if !self.continued && self.prefixes < 3 {
                let mut prefix = [0u8; 7];
                let (minimum, n) = match self.prefixes {
                    0 => (16, 7), // vendor length, comment count and framing
                    1 => (8, 7),
                    _ => (1, 1),
                };
                if len < minimum {
                    return Err(Error::Invalid("short Vorbis packet".into()));
                }
                if skip != 0 {
                    reader.seek(SeekFrom::Current(skip))?;
                }
                reader
                    .read_exact(&mut prefix[..n])
                    .map_err(|e| map_eof(e, "truncated OGG page payload"))?;
                let valid = match self.prefixes {
                    0 => &prefix == b"\x03vorbis",
                    1 => &prefix == b"\x05vorbis",
                    _ => prefix[0] & 1 == 0,
                };
                if !valid {
                    return Err(Error::Invalid("unexpected Vorbis packet".into()));
                }
                self.prefixes += 1;
                skip = i64::from(len) - n as i64;
            } else {
                skip += i64::from(len);
            }
            self.continued = len == 255;
            if !self.continued && self.prefixes == 3 {
                audio += 1;
            }
        }
        if skip > 0 {
            reader.seek(SeekFrom::Current(skip))?;
        }
        let g = i64::from_le_bytes(hdr[6..14].try_into().unwrap());
        if last && (self.continued || audio == 0) {
            return Err(Error::Invalid("incomplete Vorbis audio".into()));
        }
        if !laces.iter().any(|&n| n < 255) {
            if g != -1 {
                return Err(Error::Invalid("invalid Vorbis continuation granule".into()));
            }
        } else {
            // At most half a large transform of PCM advances per packet.
            if g < self.granule || g - self.granule > audio * self.max_samples {
                return Err(Error::Invalid("invalid Vorbis granule position".into()));
            }
            self.granule = g;
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(u64, u32, u16), Error> {
        if self.prefixes != 3 {
            return Err(Error::Invalid("incomplete Vorbis audio".into()));
        }
        Ok((self.granule as u64, self.rate, self.channels))
    }
}
