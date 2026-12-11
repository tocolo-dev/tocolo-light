/- Independent semantic target for BERT v0.22.2's CJK word boundaries.
   The argument is a Unicode scalar value. All intervals are half open. -/
namespace Lexcount

def bertCjk (code : Nat) : Bool :=
  [(0x3400, 0x4dc0), (0x4e00, 0xa000), (0xf900, 0xfb00),
   (0x20000, 0x2a6e0), (0x2a700, 0x2b820), (0x2b920, 0x2ceb0),
   (0x2f800, 0x2fa20)].any (fun (lo, hi) => lo ≤ code && code < hi)

example : bertCjk 0x4e00 = true := by decide
example : bertCjk 0x9fff = true := by decide
example : bertCjk 0xa000 = false := by decide
example : bertCjk 0x2b740 = true := by decide
example : bertCjk 0x2fa20 = false := by decide

end Lexcount
