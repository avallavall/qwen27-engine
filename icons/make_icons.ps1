# Draws the start-shortcut icons: the colour gradient of each mode, "Q27", the bits and the split written on it.
# 48 px and up: three lines (Q27 / "8 bit" / "PP"); 32 px: two lines; 16-24 px: one big glyph.
#   powershell -ExecutionPolicy Bypass -File icons\make_icons.ps1        (rewrites the .ico files next to it)
param([string]$OutDir = "")
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System; using System.Drawing; using System.Drawing.Drawing2D; using System.Drawing.Imaging; using System.Drawing.Text;
public static class IconArt {
  // text as a path, scaled to fit maxW x maxH, centred on (cx, cy)
  static void Text(Graphics g, string s, float cx, float cy, float maxW, float maxH, Brush b) {
    using (var p = new GraphicsPath()) {
      using (var ff = new FontFamily("Segoe UI")) p.AddString(s, ff, (int)FontStyle.Bold, 100f, new PointF(0, 0), StringFormat.GenericTypographic);
      var r = p.GetBounds();
      float k = Math.Min(maxW / r.Width, maxH / r.Height);
      using (var m = new Matrix()) {
        m.Translate(cx, cy); m.Scale(k, k); m.Translate(-(r.X + r.Width / 2), -(r.Y + r.Height / 2));
        p.Transform(m);
      }
      g.FillPath(b, p);
    }
  }
  public static Bitmap Draw(int S, Color top, Color bot, string bits, string split, string glyph) {
    var bm = new Bitmap(S, S, PixelFormat.Format32bppArgb);
    using (var g = Graphics.FromImage(bm)) {
      g.SmoothingMode = SmoothingMode.AntiAlias; g.PixelOffsetMode = PixelOffsetMode.HighQuality;
      using (var lg = new LinearGradientBrush(new Rectangle(0, -1, S, S + 2), top, bot, 90f)) g.FillRectangle(lg, 0, 0, S, S);
      var white = Brushes.White;
      using (var soft = new SolidBrush(Color.FromArgb(215, 255, 255, 255)))
      using (var band = new SolidBrush(Color.FromArgb(70, 0, 0, 0))) {
        if (S <= 24) {
          Text(g, glyph, S / 2f, S / 2f, S * 0.80f, S * 0.70f, white);
        } else if (S < 48) {
          Text(g, bits, S / 2f, S * 0.30f, S * 0.86f, S * 0.36f, white);
          g.FillRectangle(band, 0, S * 0.58f, S, S * 0.42f);
          Text(g, split, S / 2f, S * 0.79f, S * 0.86f, S * 0.26f, white);
        } else {
          Text(g, "Q27", S / 2f, S * 0.17f, S * 0.56f, S * 0.17f, soft);
          Text(g, bits, S / 2f, S * 0.475f, S * 0.86f, S * 0.27f, white);
          g.FillRectangle(band, 0, S * 0.69f, S, S * 0.31f);
          Text(g, split, S / 2f, S * 0.845f, S * 0.84f, S * 0.17f, white);
        }
      }
    }
    return bm;
  }
}
"@
# Gradient ends (top -> bottom) of each mode: blue = IQ3_S tensor split, green = Q8_0 layer split, yellow = Q6_K layer
# split, teal = Q8_0 hybrid split, orange = Q6_K hybrid split. A new mode: add a line to $modes and run the script.
function Get-Grad([int[]]$top, [int[]]$bot) {
  @([Drawing.Color]::FromArgb($top[0], $top[1], $top[2]), [Drawing.Color]::FromArgb($bot[0], $bot[1], $bot[2]))
}
$sp = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $OutDir) { $OutDir = $sp }
$modes = @(
  @{ file = "q27-3bit-tp.ico"; grad = Get-Grad (31, 28, 77) (98, 101, 239); bits = "3 bit"; split = "TP";      glyph = "3" },
  @{ file = "q27-8bit-pp.ico"; grad = Get-Grad (25, 70, 40) (89, 218, 132); bits = "8 bit"; split = "PP";      glyph = "8" },
  @{ file = "q27-6bit-pp.ico"; grad = Get-Grad (83, 70, 22) (255, 218, 82); bits = "6 bit"; split = "PP";      glyph = "6" },
  @{ file = "q27-8bit-hybrid.ico"; grad = Get-Grad (16, 62, 74) (64, 200, 222); bits = "8 bit"; split = "TP+PP"; glyph = "8" },
  @{ file = "q27-6bit-hybrid.ico"; grad = Get-Grad (92, 44, 14) (255, 146, 56); bits = "6 bit"; split = "TP+PP"; glyph = "6" }
)
New-Item -ItemType Directory -Force $OutDir | Out-Null
foreach ($m in $modes) {
  $sizes = 16, 24, 32, 48, 64, 128, 256
  $pngs = foreach ($s in $sizes) {
    $bm = [IconArt]::Draw($s, $m.grad[0], $m.grad[1], $m.bits, $m.split, $m.glyph)
    $ms = New-Object IO.MemoryStream; $bm.Save($ms, [Drawing.Imaging.ImageFormat]::Png)
    , $ms.ToArray()
  }
  $ms = New-Object IO.MemoryStream; $w = New-Object IO.BinaryWriter($ms)
  $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]$sizes.Count)
  $off = 6 + 16 * $sizes.Count
  for ($i = 0; $i -lt $sizes.Count; $i++) {
    $d = if ($sizes[$i] -ge 256) { 0 } else { $sizes[$i] }
    $w.Write([byte]$d); $w.Write([byte]$d); $w.Write([byte]0); $w.Write([byte]0)
    $w.Write([uint16]1); $w.Write([uint16]32); $w.Write([uint32]$pngs[$i].Length); $w.Write([uint32]$off)
    $off += $pngs[$i].Length
  }
  foreach ($p in $pngs) { $w.Write($p) }
  $w.Flush(); [IO.File]::WriteAllBytes((Join-Path $OutDir $m.file), $ms.ToArray())
  "wrote $($m.file)"
}
