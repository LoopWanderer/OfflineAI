# Fonts for the wedding invitations

`lettering.py` picks the font for every word of the wording: the first one below that
has all its letters.

| Font | Used for | File | Size | Where it comes from |
|---|---|---|---|---|
| Great Vibes 1.103 | the couple's names (`WEDDING_INVITE_TITLE_FONT`); Latin and Cyrillic | `GreatVibes-Regular.ttf` | 458 KB | in this repository, from [google/fonts](https://github.com/google/fonts/tree/c1eda9233c33ad7775b27efd794f931095cf6133/ofl/greatvibes) |
| EB Garamond 1.002 | everything else (`WEDDING_INVITE_BODY_FONT`), and names in Greek | `EBGaramond-Regular.ttf` | 627 KB | in this repository, from [octaviopardo/EBGaramond12](https://github.com/octaviopardo/EBGaramond12/tree/106a4a6d377987459ae5e68673a4570f13b957fb/fonts/ttf) |
| Noto Serif CJK 2.003 | Chinese, Japanese and Korean | `NotoSerifCJK-Regular.ttc` | 26 MB | **download it** (below), from [notofonts/noto-cjk](https://github.com/notofonts/noto-cjk/tree/Serif2.003/Serif) |

All three are under the SIL Open Font License 1.1: `GreatVibes-OFL.txt`,
`EBGaramond-OFL.txt` and `NotoSerifCJK-OFL.txt`.

## Adding Noto Serif CJK

On a computer with internet, from the project's folder:

    env/bin/python scripts/download_all.py --phase 6 --only invitation_fonts

For an offline computer, copy `NotoSerifCJK-Regular.ttc` into this folder. Git ignores it.
Restart the app afterwards.

## When a font is missing or lacks a letter

The app goes on to the fonts in `config.WEDDING_INVITE_FALLBACK_FONTS`, looked up here and
among the system's fonts. A letter that none of them has (an emoji, for example) is
refused with a message that names it, before the picture is made.

To use other fonts, put them here or install them on the system, and name them with
`OFFLINE_AI_WEDDING_INVITE_TITLE_FONT` / `OFFLINE_AI_WEDDING_INVITE_BODY_FONT`.
