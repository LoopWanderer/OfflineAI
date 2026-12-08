# Brand Designer fonts

Drop `.ttf` / `.otf` files here to use them in the wordmark and the brand kit.
The Brand Designer looks for the file names listed in `config.BRAND_FONTS`
(for example `Inter-Bold.ttf`, `PlayfairDisplay-Bold.ttf`,
`Montserrat-Bold.ttf`, `JetBrainsMono-Bold.ttf`) in this folder first, then in
the system font folders (Windows `C:\Windows\Fonts`, Linux `/usr/share/fonts`,
macOS `/Library/Fonts`). With nothing found it uses Pillow's built-in font and
the kit says so.

No font files are committed: check each font's license before adding it (the
four names above are all SIL Open Font License fonts).
