import os

import torch
import torch.nn.functional as F
import torch.utils.data
from loguru import logger

from module.mel_processing import spec_to_mel_torch, spectrogram_torch
from module.speech_samples import SSL_DIR, SV_DIR, WAV_DIR, SpeechSample
from tools.model_versions import SPEAKER_EMBEDDING_VERSIONS
from tools.utils.audio import load_audio

_SPEC_MIN = -12
_SPEC_MAX = 2
_CFM_MELS = 100


class _SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, hparams, samples: list[SpeechSample]):
        self.exp_dir = hparams.exp_dir
        self.sampling_rate = hparams.sampling_rate
        self.filter_length = hparams.filter_length
        self.hop_length = hparams.hop_length
        self.win_length = hparams.win_length
        self.samples = samples
        self.lengths = [sample.spec_frames for sample in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        text = torch.FloatTensor(sample.phoneme_ids)
        try:
            return self._features(sample.name, text)
        except Exception:
            logger.exception("음성 또는 특징 file 을 읽지 못했습니다: {}", sample.name)
            return self._silence(text[-1:])

    def _features(self, name, text):
        raise NotImplementedError

    def _silence(self, text):
        raise NotImplementedError

    def _wav_path(self, name):
        return os.path.join(self.exp_dir, WAV_DIR, name)

    def _load_spec(self, name):
        wav = torch.FloatTensor(load_audio(self._wav_path(name), self.sampling_rate)).unsqueeze(0)
        spec = spectrogram_torch(
            wav, self.filter_length, self.sampling_rate, self.hop_length, self.win_length, center=False,
        )
        return wav, torch.squeeze(spec, 0)

    def _load_feature(self, directory, name):
        return torch.load(os.path.join(self.exp_dir, directory, f"{name}.pt"), map_location="cpu").detach()

    def _load_ssl(self, name, spec_frames):
        ssl = self._load_feature(SSL_DIR, name)
        if ssl.shape[-1] != spec_frames:
            ssl = F.pad(ssl.float(), (0, 1), mode="replicate").to(ssl.dtype)
        return ssl


class TextAudioSpeakerLoader(_SpeechDataset):
    def __init__(self, hparams, samples: list[SpeechSample], *, with_sv: bool):
        super().__init__(hparams, samples)
        self.with_sv = with_sv

    def _features(self, name, text):
        wav, spec = self._load_spec(name)
        features = (self._load_ssl(name, spec.shape[-1]), spec, wav, text)
        if not self.with_sv:
            return features
        return (*features, self._load_feature(SV_DIR, name))

    def _silence(self, text):
        features = (torch.zeros(1, 768, 100), torch.zeros(1025, 100), torch.zeros(1, 100 * self.hop_length), text)
        return (*features, torch.zeros(1, 20480)) if self.with_sv else features


class _CfmSpeechDataset(_SpeechDataset):
    silence_mel_frames: int

    def _features(self, name, text):
        wav, spec = self._load_spec(name)
        mel = torch.squeeze(self._mel_of(name, wav), 0)
        mel = (mel - _SPEC_MIN) / (_SPEC_MAX - _SPEC_MIN) * 2 - 1
        return self._load_ssl(name, spec.shape[-1]), spec, mel, text

    def _silence(self, text):
        return torch.zeros(1, 768, 96), torch.zeros(1025, 96), torch.zeros(_CFM_MELS, self.silence_mel_frames), text

    def _mel_of(self, name, wav):
        raise NotImplementedError


class TextAudioSpeakerLoaderV3(_CfmSpeechDataset):
    silence_mel_frames = 180

    def _mel_of(self, name, wav):
        wav24 = torch.FloatTensor(load_audio(self._wav_path(name), 24000)).unsqueeze(0)
        spec = spectrogram_torch(wav24, 1024, 24000, 256, 1024, center=False)
        return spec_to_mel_torch(spec, 1024, _CFM_MELS, 24000, 0, None)


class TextAudioSpeakerLoaderV4(_CfmSpeechDataset):
    silence_mel_frames = 192

    def _mel_of(self, name, wav):
        spec = spectrogram_torch(wav, 1280, 32000, 320, 1280, center=False)
        return spec_to_mel_torch(spec, 1280, _CFM_MELS, 32000, 0, None)


class TextAudioSpeakerCollate:
    def __init__(self, return_ids=False, version=None):
        self.return_ids = return_ids
        self.is_v2Pro = version in SPEAKER_EMBEDDING_VERSIONS

    def __call__(self, batch):
        _, ids_sorted_decreasing = torch.sort(torch.LongTensor([x[1].size(1) for x in batch]), dim=0, descending=True)

        max_ssl_len = max([x[0].size(2) for x in batch])
        max_ssl_len = int(2 * ((max_ssl_len // 2) + 1))
        max_spec_len = max([x[1].size(1) for x in batch])
        max_spec_len = int(2 * ((max_spec_len // 2) + 1))
        max_wav_len = max([x[2].size(1) for x in batch])
        max_text_len = max([x[3].size(0) for x in batch])

        ssl_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))
        text_lengths = torch.LongTensor(len(batch))

        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        ssl_padded = torch.FloatTensor(len(batch), batch[0][0].size(1), max_ssl_len)
        text_padded = torch.LongTensor(len(batch), max_text_len)

        spec_padded.zero_()
        wav_padded.zero_()
        ssl_padded.zero_()
        text_padded.zero_()

        if self.is_v2Pro:
            sv_embs = torch.FloatTensor(len(batch), 20480)

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            ssl = row[0]
            ssl_padded[i, :, : ssl.size(2)] = ssl[0, :, :]
            ssl_lengths[i] = ssl.size(2)

            spec = row[1]
            spec_padded[i, :, : spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, : wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)

            text = row[3]
            text_padded[i, : text.size(0)] = text
            text_lengths[i] = text.size(0)

            if self.is_v2Pro:
                sv_embs[i] = row[4]
        if self.is_v2Pro:
            return (
                ssl_padded,
                ssl_lengths,
                spec_padded,
                spec_lengths,
                wav_padded,
                wav_lengths,
                text_padded,
                text_lengths,
                sv_embs,
            )
        else:
            return (
                ssl_padded,
                ssl_lengths,
                spec_padded,
                spec_lengths,
                wav_padded,
                wav_lengths,
                text_padded,
                text_lengths,
            )


class TextAudioSpeakerCollateV3:
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        _, ids_sorted_decreasing = torch.sort(torch.LongTensor([x[1].size(1) for x in batch]), dim=0, descending=True)
        max_ssl_len = max([x[0].size(2) for x in batch])

        max_ssl_len1 = int(8 * ((max_ssl_len // 8) + 1))
        max_ssl_len = int(2 * ((max_ssl_len // 2) + 1))


        max_spec_len = max([x[1].size(1) for x in batch])
        max_spec_len = int(2 * ((max_spec_len // 2) + 1))

        max_text_len = max([x[3].size(0) for x in batch])
        max_mel_len = int(max_ssl_len1 * 1.25 * 1.5)

        ssl_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        text_lengths = torch.LongTensor(len(batch))
        mel_lengths = torch.LongTensor(len(batch))

        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        mel_padded = torch.FloatTensor(len(batch), batch[0][2].size(0), max_mel_len)
        ssl_padded = torch.FloatTensor(len(batch), batch[0][0].size(1), max_ssl_len)
        text_padded = torch.LongTensor(len(batch), max_text_len)

        spec_padded.zero_()
        mel_padded.zero_()
        ssl_padded.zero_()
        text_padded.zero_()

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]
            ssl = row[0]
            ssl_padded[i, :, : ssl.size(2)] = ssl[0, :, :]
            ssl_lengths[i] = ssl.size(2)

            spec = row[1]
            spec_padded[i, :, : spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)


            mel = row[2]
            mel_padded[i, :, : mel.size(1)] = mel
            mel_lengths[i] = mel.size(1)

            text = row[3]
            text_padded[i, : text.size(0)] = text
            text_lengths[i] = text.size(0)

        return ssl_padded, spec_padded, mel_padded, ssl_lengths, spec_lengths, text_padded, text_lengths, mel_lengths


class TextAudioSpeakerCollateV4:
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        _, ids_sorted_decreasing = torch.sort(torch.LongTensor([x[1].size(1) for x in batch]), dim=0, descending=True)
        max_ssl_len = max([x[0].size(2) for x in batch])
        max_ssl_len = int(2 * ((max_ssl_len // 2) + 1))
        max_spec_len = max([x[1].size(1) for x in batch])
        max_spec_len = int(2 * ((max_spec_len // 2) + 1))
        max_text_len = max([x[3].size(0) for x in batch])

        ssl_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        text_lengths = torch.LongTensor(len(batch))
        mel_lengths = torch.LongTensor(len(batch))

        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        mel_padded = torch.FloatTensor(len(batch), batch[0][2].size(0), max_spec_len * 2)
        ssl_padded = torch.FloatTensor(len(batch), batch[0][0].size(1), max_ssl_len)
        text_padded = torch.LongTensor(len(batch), max_text_len)

        spec_padded.zero_()
        mel_padded.zero_()
        ssl_padded.zero_()
        text_padded.zero_()

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]
            ssl = row[0]
            ssl_padded[i, :, : ssl.size(2)] = ssl[0, :, :]
            ssl_lengths[i] = ssl.size(2)

            spec = row[1]
            spec_padded[i, :, : spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)


            mel = row[2]
            mel_padded[i, :, : mel.size(1)] = mel
            mel_lengths[i] = mel.size(1)

            text = row[3]
            text_padded[i, : text.size(0)] = text
            text_lengths[i] = text.size(0)

        return ssl_padded, spec_padded, mel_padded, ssl_lengths, spec_lengths, text_padded, text_lengths, mel_lengths


