# frozen_string_literal: true

Gem::Specification.new do |spec|
  spec.name = "lexcount"
  spec.version = "2.0.0"
  spec.authors = ["Lexcount Contributors"]
  spec.license = "MIT"
  spec.summary = "Offline, model-aware token counting, budgeting, and cost estimation"
  spec.description = "Zero-dependency Ruby Fiddle bindings to the compiled Lexcount Rust core for offline token counting, UTF-8 byte spans, structured request profiling, multimodal sizing, and cost estimation."
  spec.files = ["lib/lexcount.rb", "LICENSE", "README.md"]
  spec.require_paths = ["lib"]
  spec.required_ruby_version = ">= 3.1"
  spec.metadata = {
    "rubygems_mfa_required" => "true",
  }
end
