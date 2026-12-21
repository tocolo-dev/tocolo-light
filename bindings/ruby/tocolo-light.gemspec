# frozen_string_literal: true

# Build inside the staging directory created by scripts/package_extra.py.
Gem::Specification.new do |spec|
  spec.name = "tocolo-light"
  spec.version = "0.1.0"
  spec.authors = ["Tocolo Light contributors"]
  spec.summary = "Offline token estimates for UTF-8 text, chat messages, and media metadata"
  spec.homepage = "https://tocolo-dev.github.io/tocolo-light/"
  spec.license = "MIT"
  spec.metadata = {
    "source_code_uri" => "https://github.com/tocolo-dev/tocolo-light",
    "documentation_uri" => "https://github.com/tocolo-dev/tocolo-light/tree/main/docs"
  }
  spec.required_ruby_version = ">= 2.6"
  spec.platform = Gem::Platform.new(ENV.fetch("TOCOLO_RUBY_PLATFORM"))
  spec.files = ["LICENSE", "NOTICE", "lib/tocolo_light.rb", ENV.fetch("TOCOLO_RUBY_LIB")]
  spec.require_paths = ["lib"]
end
