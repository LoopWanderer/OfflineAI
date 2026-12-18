# Brand Designer fonts

Drop `.ttf` / `.otf` / `.ttc` files here to use them in the wordmark and the
brand kit. The Brand Designer looks for the file names listed in
`config.BRAND_FONTS`, a title (bold) and a body (regular) file per font: for
example `Inter-Bold.ttf` + `Inter-Regular.ttf`, `PlayfairDisplay-Bold.ttf` +
`PlayfairDisplay-Regular.ttf`, `Montserrat-Bold.ttf` + `Montserrat-Regular.ttf`,
`JetBrainsMono-Bold.ttf` + `JetBrainsMono-Regular.ttf`. From Google Fonts, take the
files in the download's `static` folder; for Inter they are called `Inter_18pt-Bold.ttf`
and `Inter_18pt-Regular.ttf` (24pt and 28pt are found too). Without the body file the
body text falls back to a system font.

**The fonts are looked up once, when the app starts** (KI-274): restart the app after adding a
file here, or the kit goes on using the font it found before. It searches this folder first, then the
system font folders, recursively (Windows `%WINDIR%\Fonts` and
`%LOCALAPPDATA%\Microsoft\Windows\Fonts`; Linux `/usr/share/fonts`,
`/usr/local/share/fonts`, `~/.fonts`, `~/.local/share/fonts`; macOS
`/Library/Fonts`, `/System/Library/Fonts`, `~/Library/Fonts`). With nothing found
it uses Pillow's built-in font and the kit says so.

No font files are committed: check each font's license before adding it (the
four names above are all SIL Open Font License fonts).
