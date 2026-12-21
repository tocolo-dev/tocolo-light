# frozen_string_literal: true

require "fiddle"

# Offline raw-text token estimates. This adapter accepts UTF-8 or binary strings.
module TocoloLight
  VERSION = "0.1.0"
  MODES = %i[balanced fast full tiny].freeze
  V3_MODES = %i[balanced fast full tiny selective].freeze

  module Native
    extend self
    name = case RUBY_PLATFORM
           when /darwin/ then "libtocolo_light.dylib"
           when /mswin|mingw/ then "tocolo_light.dll"
           else "libtocolo_light.so"
           end
    path = ENV.fetch("TOCOLO_LIGHT_LIBRARY") { File.join(__dir__, name) }
    raise LoadError, "Expected an absolute library path" unless File.absolute_path(path) == path
    LIB = Fiddle.dlopen(path)
    INT = Fiddle::TYPE_INT
    PTR = Fiddle::TYPE_VOIDP
    LEN = Fiddle::TYPE_SIZE_T

    def self.bind(name, args, result)
      Fiddle::Function.new(LIB["tocolo_light_v1_#{name}"], args, result)
    end

    raise LoadError, "Incompatible Tocolo Light ABI" unless bind("abi_version", [], INT).call == 1
    RESOLVE = bind("resolve", [PTR, LEN], INT)
    FAMILY = bind("family_name", [INT], PTR)
    COUNT = bind("estimate", [INT, INT, PTR, LEN, PTR], INT)
    RESOLVE_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_resolve"], [PTR, LEN], INT)
    rescue Fiddle::DLError
      RESOLVE
    end
    RESOLVE_LOOSE_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_resolve_loose"], [PTR, LEN], INT)
    rescue Fiddle::DLError
      nil
    end
    PROFILE_NAME_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_profile_name"], [INT], PTR)
    rescue Fiddle::DLError
      FAMILY
    end
    COUNT_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_estimate"], [INT, INT, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    PREFIX_V3 = begin
      Fiddle::Function.new(
        LIB["tocolo_light_v3_prefix_within_tokens"],
        [INT, PTR, LEN, Fiddle::TYPE_LONG_LONG, PTR],
        INT
      )
    rescue Fiddle::DLError
      nil
    end
    STREAM_INIT_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_stream_init"], [INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    STREAM_RESUME_V3 = begin
      Fiddle::Function.new(
        LIB["tocolo_light_v3_stream_resume"],
        [INT, PTR, LEN, Fiddle::TYPE_LONG_LONG, PTR],
        INT
      )
    rescue Fiddle::DLError
      nil
    end
    STREAM_PUSH_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_stream_push"], [PTR, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    STREAM_TOKENS_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_stream_tokens"], [PTR, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    FRAG_PREPARE_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_fragment_prepare"], [INT, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    FRAG_JOIN_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_fragment_join"], [PTR, PTR, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    FRAG_TOKENS_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_fragment_tokens"], [PTR, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    FRAG_AVERAGED_TOKENS_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_fragment_averaged_tokens"], [PTR, PTR], INT)
    rescue Fiddle::DLError
      nil
    end

    def self.buffer(text)
      raise TypeError, "Expected String" unless text.is_a?(String)
      # String is mutable. Keep an immutable snapshot during the native call.
      String.new(text, encoding: Encoding::BINARY).freeze
    end
  end
  private_constant :Native

  Estimate = Struct.new(:tokens, :sampled_bytes, :total_bytes, :family, :mode, keyword_init: true) do
    def quality
      "estimate"
    end

    def method
      "tocolo-light-v1"
    end

    def sampled?
      sampled_bytes < total_bytes
    end
  end

  class Estimator
    attr_reader :family, :mode

    def initialize(model = "o200k", mode: :balanced)
      @mode = mode
      @index = MODES.index(mode)
      raise ArgumentError, "Invalid Tocolo Light mode" unless @index
      bytes = Native.buffer(model)
      @id = Native::RESOLVE.call(bytes, bytes.bytesize)
      raise ArgumentError, "Unknown Tocolo Light model or family" if @id.negative?
      @family = Native::FAMILY.call(@id).to_s.freeze
      freeze
    end

    def estimate(text)
      bytes = Native.buffer(text)
      output = Fiddle::Pointer.malloc(16, Fiddle::RUBY_FREE)
      status = Native::COUNT.call(@id, @index, bytes, bytes.bytesize, output)
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      tokens, sampled = output[0, 16].unpack("Q2")
      Estimate.new(tokens: tokens, sampled_bytes: sampled, total_bytes: bytes.bytesize,
                   family: @family, mode: @mode).freeze
    end

    def tokens(text)
      estimate(text).tokens
    end
  end

  V3Estimate = Struct.new(:tokens, :sampled_bytes, :total_bytes, :family, :mode, keyword_init: true) do
    def quality
      "estimate"
    end

    def method
      "tocolo-light-v3"
    end

    def sampled?
      sampled_bytes < total_bytes
    end
  end

  class V3Estimator
    attr_reader :family, :mode

    def initialize(model = "universal", mode: :selective, strict: true)
      raise LoadError, "Loaded library was built without v3 support" unless Native::COUNT_V3
      @mode = mode
      @index = V3_MODES.index(mode)
      raise ArgumentError, "Invalid Tocolo Light v3 mode" unless @index
      bytes = Native.buffer(model)
      resolver = strict ? Native::RESOLVE_V3 : Native::RESOLVE_LOOSE_V3
      raise LoadError, "Loaded library was built without loose v3 resolution" unless resolver
      @id = resolver.call(bytes, bytes.bytesize)
      raise ArgumentError, "Unknown Tocolo Light model or family" if @id.negative?
      @family = Native::PROFILE_NAME_V3.call(@id).to_s.freeze
      freeze
    end

    def self.for_model(model, mode: :selective)
      new(model, mode: mode, strict: false)
    end

    def estimate(text)
      bytes = Native.buffer(text)
      output = Fiddle::Pointer.malloc(16, Fiddle::RUBY_FREE)
      status = Native::COUNT_V3.call(@id, @index, bytes, bytes.bytesize, output)
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      tokens, sampled = output[0, 16].unpack("Q2")
      V3Estimate.new(tokens: tokens, sampled_bytes: sampled, total_bytes: bytes.bytesize,
                     family: @family, mode: @mode).freeze
    end

    def tokens(text)
      estimate(text).tokens
    end

    def fits?(text, max_tokens)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      tokens(text) <= max_tokens
    end

    def prefix_within_tokens(text, max_tokens)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      bytes = Native.buffer(text)
      output = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::PREFIX_V3.call(@id, bytes, bytes.bytesize, max_tokens, output)
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      output[0, 8].unpack1("Q")
    end

    def truncate(text, max_tokens)
      cut = prefix_within_tokens(text, max_tokens)
      bytes = Native.buffer(text)
      bytes.byteslice(0, cut).force_encoding(Encoding::UTF_8)
    end

    def stream
      V3Stream.from_id(@id, @family)
    end

    def resume(prefix, known_tokens)
      V3Stream.resume_id(@id, @family, prefix, known_tokens)
    end

    def prepare(text)
      V3Fragment.prepare_id(@id, @family, text)
    end
  end

  class V3Stream
    attr_reader :family

    def self.from_id(id, family)
      raise LoadError, "Loaded library was built without v3 stream support" unless Native::STREAM_INIT_V3
      buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      status = Native::STREAM_INIT_V3.call(id, buf)
      raise ArgumentError, "Unknown Tocolo Light model or family" unless status.zero?
      obj = allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@family, family)
      obj
    end

    def self.resume_id(id, family, prefix, known_tokens)
      raise LoadError, "Loaded library was built without v3 resume support" unless Native::STREAM_RESUME_V3
      raise ArgumentError, "known_tokens must be non-negative" unless known_tokens.is_a?(Integer) && known_tokens >= 0
      bytes = Native.buffer(prefix)
      buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      status = Native::STREAM_RESUME_V3.call(id, bytes, bytes.bytesize, known_tokens, buf)
      raise ArgumentError, "Invalid UTF-8 prefix" if status == -2
      raise ArgumentError, "Invalid prefix token count" unless status.zero?
      obj = allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@family, family)
      obj
    end

    def self.resume(prefix, known_tokens, model = "universal", strict: true)
      est = V3Estimator.new(model, mode: :full, strict: strict)
      resume_id(est.instance_variable_get(:@id), est.family, prefix, known_tokens)
    end

    def initialize(model = "universal", strict: true)
      est = V3Estimator.new(model, mode: :full, strict: strict)
      s = est.stream
      @buf = s.instance_variable_get(:@buf)
      @family = s.family
    end

    def copy
      buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      buf[0, 40] = @buf[0, 40]
      obj = self.class.allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@family, @family)
      obj
    end

    def push(chunk)
      bytes = Native.buffer(chunk)
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::STREAM_PUSH_V3.call(@buf, bytes, bytes.bytesize, out)
      raise ArgumentError, "Invalid UTF-8 chunk" unless status.zero?
      out[0, 8].unpack1("Q")
    end

    def tokens
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::STREAM_TOKENS_V3.call(@buf, out)
      raise RuntimeError, "Corrupt v3 stream state" unless status.zero?
      out[0, 8].unpack1("Q")
    end
  end

  class V3Fragment
    attr_reader :family

    def self.prepare_id(id, family, text)
      raise LoadError, "Loaded library was built without v3 fragment support" unless Native::FRAG_PREPARE_V3
      bytes = Native.buffer(text)
      buf = Fiddle::Pointer.malloc(64, Fiddle::RUBY_FREE)
      status = Native::FRAG_PREPARE_V3.call(id, bytes, bytes.bytesize, buf)
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      obj = allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@id, id)
      obj.instance_variable_set(:@family, family)
      obj.freeze
    end

    def initialize(text, model = "universal", strict: true)
      est = V3Estimator.new(model, mode: :full, strict: strict)
      f = est.prepare(text)
      @buf = f.instance_variable_get(:@buf)
      @id = f.instance_variable_get(:@id)
      @family = f.family
      freeze
    end

    def join(other)
      raise TypeError, "Expected V3Fragment" unless other.is_a?(V3Fragment)
      buf = Fiddle::Pointer.malloc(64, Fiddle::RUBY_FREE)
      status = Native::FRAG_JOIN_V3.call(@buf, other.instance_variable_get(:@buf), buf)
      raise ArgumentError, "Cannot join V3Fragments from different families" if status == -1
      raise RuntimeError, "Corrupt v3 fragment state" unless status.zero?
      obj = self.class.allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@id, @id)
      obj.instance_variable_set(:@family, @family)
      obj.freeze
    end

    def splice(insert, suffix)
      mid = self.class.prepare_id(@id, @family, insert)
      join(mid).join(suffix).tokens
    end

    def tokens
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::FRAG_TOKENS_V3.call(@buf, out)
      raise RuntimeError, "Corrupt v3 fragment state" unless status.zero?
      out[0, 8].unpack1("Q")
    end

    def averaged_tokens
      raise LoadError, "Loaded library was built without averaged_tokens support" unless Native::FRAG_AVERAGED_TOKENS_V3
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::FRAG_AVERAGED_TOKENS_V3.call(@buf, out)
      raise RuntimeError, "Corrupt v3 fragment state" unless status.zero?
      out[0, 8].unpack1("Q")
    end
  end
end
