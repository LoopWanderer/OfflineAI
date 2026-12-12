# Brand Designer fonts

Drop `.ttf` / `.otf` / `.ttc` files here to use them in the wordmark and the
brand kit. The Brand Designer looks for the file names listed in
`config.BRAND_FONTS`, a title (bold) and a body (regular) file per font: for
example `Inter-Bold.ttf` + `Inter-Regular.ttf`, `PlayfairDisplay-Bold.ttf` +
`PlayfairDisplay-Regular.ttf`, `Montserrat-Bold.ttf` + `Montserrat-Regular.ttf`,
`JetBrainsMono-Bold.ttf` + `JetBrainsMono-Regular.ttf`. Without the body file the
body text falls back to a system font. It searches this folder first, then the
system font folders, recursively (Windows `%WINDIR%\Fonts` and
`%LOCALAPPDATA%\Microsoft\Windows\Fonts`; Linux `/usr/share/fonts`,
`/usr/local/share/fonts`, `~/.fonts`, `~/.local/share/fonts`; macOS
`/Library/Fonts`, `/System/Library/Fonts`, `~/Library/Fonts`). With nothing found
it uses Pillow's built-in font and the kit says so.

No font files are committed: check each font's license before adding it (the
four names above are all SIL Open Font License fonts).
