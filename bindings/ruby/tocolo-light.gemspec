# frozen_string_literal: true

# Build inside the staging directory created by scripts/package_extra.py.
Gem::Specification.new do |spec|
  spec.name = "tocolo-light"
  spec.version = "0.1.0"
  spec.authors = ["Tocolo Light contributors"]
  spec.summary = "Offline raw-text token estimates with model-specific heuristics"
  spec.license = "MIT"
  spec.required_ruby_version = ">= 2.6"
  spec.platform = Gem::Platform.new(ENV.fetch("TOCOLO_RUBY_PLATFORM"))
  spec.files = ["LICENSE", "NOTICE", "lib/tocolo_light.rb", ENV.fetch("TOCOLO_RUBY_LIB")]
  spec.require_paths = ["lib"]
end
