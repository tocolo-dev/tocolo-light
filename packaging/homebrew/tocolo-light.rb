# Homebrew formula template for Tocolo Light (update url and sha256 per GitHub release tag).
class TocoloLight < Formula
  desc "Fast offline token estimator for UTF-8 text, codebases, chat, tools, and media"
  homepage "https://tocolo-dev.github.io/tocolo-light/"
  url "https://github.com/tocolo-dev/tocolo-light/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"
  license "MIT"

  depends_on "rust" => :build

  def install
    system "cargo", "build", "--release", "--locked", "-p", "tocolo-light", "-p", "tocolo-light-native"
    bin.install "target/release/tocolo-light"
    lib.install shared_library("target/release/libtocolo_light")
    include.install "bindings/include/tocolo_light.h"
    include.install "bindings/cpp/tocolo_light.hpp"
    pc = File.read("packaging/tocolo-light.pc.in").gsub("@VERSION@", version.to_s)
    (lib/"pkgconfig/tocolo-light.pc").write(pc)
    (lib/"cmake/TocoloLight").install "packaging/TocoloLightConfig.cmake"
  end

  test do
    assert_equal "2", shell_output("#{bin}/tocolo-light -m gpt-4o 'hello world'").strip
  end
end
