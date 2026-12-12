# frozen_string_literal: true

require "fiddle"
require "json"
require "rbconfig"

# Ruby Fiddle bindings for Tocolo over the `tocolo_v2_*` C ABI.
module Tocolo
  class Error < StandardError; end

  module Native
    require_relative "tocolo/abi"
    VOIDP_PACK = Fiddle::SIZEOF_VOIDP == 8 ? "Q" : "L"
    SIZE_T_PACK = Fiddle::SIZEOF_SIZE_T == 8 ? "Q*" : "L*"
    U64_PACK = "Q"
    U64_ARRAY_PACK = "Q*"

    @cache_mutex = Mutex.new
    @cache = {}

    def self.load(library = nil)
      path = [library, ENV["TOCOLO_LIBRARY"], ENV["TOCOLO_LIB"]].find { |v| v && !v.to_s.empty? }
      if path.nil? && [ENV["LEXCOUNT_LIBRARY"], ENV["LEXCOUNT_LIB"]].any? { |v| !v.to_s.empty? }
        raise ArgumentError, "Replace the Lexcount library override with TOCOLO_LIBRARY pointing to a Tocolo build"
      end
      path ||= default_library_path
      path = File.expand_path(path) if File.exist?(path)
      @cache_mutex.synchronize do
        return @cache[path] if @cache.key?(path)

        lib = Fiddle.dlopen(path)
        begin
          functions = { _lib: lib }
          SIGNATURES.each do |name, (arguments, result)|
            begin
              address = lib["tocolo_v2_#{name}"]
            rescue Fiddle::DLError
              raise unless OPTIONAL.include?(name)
              next
            end
            fn = Fiddle::Function.new(address, arguments, result)
            if name == :abi_version
              ver = fn.call
              raise Error, "incompatible tocolo ABI version: expected 2, got #{ver}" unless ver == 2
            end
            functions[name] = fn
          end
          @cache[path] = functions
        rescue StandardError
          lib.close
          raise
        end
      end
    end

    def self.u64_arg(val, label)
      unless val.is_a?(Integer) && val >= 0 && val <= 0xFFFFFFFFFFFFFFFF
        raise Error, "#{label} must be an integer in 0..=2**64-1"
      end

      val
    end

    # Ruby treats both "false" and 0 as truthy. Match the JSON protocol for
    # flags sent directly to the native API.
    def self.bool_flag(value, label)
      return 1 if true.equal?(value)
      return 0 if false.equal?(value)

      raise Error, "#{label} must be a boolean"
    end

    SIZE_T_SINGLE_PACK = Fiddle::SIZEOF_SIZE_T == 8 ? "Q" : "L"
    SPECIAL_MODES = { "default" => 0, "ordinary_only" => 1, "allow_all" => 2 }.freeze
    CHUNK_BOUNDARIES = { "token" => 0, "line" => 1, "paragraph" => 2, "sentence" => 3 }.freeze

    def self.u64_scratch
      Thread.current[:_tocolo_u64_scratch] ||= Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
    end

    def self.u64_scratch2
      Thread.current[:_tocolo_u64_scratch2] ||= Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
    end

    def self.ptr_scratch
      Thread.current[:_tocolo_ptr_scratch] ||= Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP, Fiddle::RUBY_FREE)
    end

    def self.size_scratch
      Thread.current[:_tocolo_size_scratch] ||= Fiddle::Pointer.malloc(Fiddle::SIZEOF_SIZE_T, Fiddle::RUBY_FREE)
    end

    def self.utf8_str_unfrozen(str, label = "string")
      raise Error, "#{label} must be a String" unless String === str

      utf8 = str.encoding == Encoding::UTF_8 ? str : str.encode(Encoding::UTF_8)
      raise Error, "#{label} must be valid UTF-8" unless utf8.valid_encoding?

      utf8
    rescue EncodingError => e
      raise Error, "#{label} must be valid UTF-8: #{e.message}"
    end

    def self.utf8_str(str, label = "string")
      raise Error, "#{label} must be a String" unless String === str

      # Snapshot as a plain String. Neither overridden bytesize nor later
      # mutation may change the buffer length passed to Fiddle.
      utf8_str_unfrozen(String.new(str), label).freeze
    end

    def self.bin_str(data, label = "data")
      raise Error, "#{label} must be a String" unless String === data

      String.new(data, encoding: Encoding::BINARY).freeze
    end

    def self.cstr(str, label = "string")
      utf8 = utf8_str(str, label)
      raise Error, "#{label} must not contain NUL bytes" if utf8.include?("\0")

      utf8
    end

    def self.path_str(path, label = "path")
      raw = path.respond_to?(:to_path) ? path.to_path : path
      cstr(raw, label)
    end

    def self.array_arg(values, label)
      if values.nil? || values.is_a?(String) || !values.respond_to?(:to_a)
        raise Error, "#{label} must be an Enumerable (not a String)"
      end

      values.to_a
    end

    def self.check_handle(ptr, kind = "handle")
      raise Error, "tocolo returned NULL #{kind}" if ptr.nil? || !ptr.is_a?(Fiddle::Pointer) || ptr.null?

      ptr
    end

    def self.default_library_path
      name = case RbConfig::CONFIG["host_os"]
             when /darwin/ then "libtocolo.dylib"
             when /mswin|mingw|cygwin/ then "tocolo.dll"
             else "libtocolo.so"
             end
      repo_root = File.expand_path("../../..", __dir__)
      if __dir__ == File.join(repo_root, "bindings", "ruby", "lib") && File.file?(File.join(repo_root, "Cargo.toml"))
        local = File.join(repo_root, "target", "release", name)
        return local if File.file?(local)
      end
      raise Error, "Set TOCOLO_LIBRARY to the path of the Tocolo shared library"
    end

    def self.read_json(api, ptr)
      raise Error, "tocolo returned NULL" if ptr.null?

      raw = begin
        ptr.to_s.force_encoding(Encoding::UTF_8)
      ensure
        api[:free].call(ptr)
      end
      parsed = JSON.parse(raw)
      if parsed.is_a?(Hash) && parsed.key?("error")
        raise Error, parsed["error"]
      end
      parsed
    end

    def self.check_err(api, ptr)
      return if ptr.null?

      read_json(api, ptr)
    end

    def self.compare_payload(models, input_key, value, cache:, exact_text:, output_tokens:, cache_read_tokens:, batch_pricing:, sort_by_cost:, only_fitting:, prices:)
      body = {
        models: array_arg(models, "models").map { |m| cstr(m, "model") },
        exact_text: exact_text,
        output_tokens: output_tokens,
        cache_read_tokens: cache_read_tokens,
        batch_pricing: batch_pricing,
        sort_by_cost: sort_by_cost,
        only_fitting: only_fitting,
        prices: prices
      }
      body[input_key] = value unless input_key.nil?
      body[:cache] = path_str(cache, "cache") unless cache.nil?
      cstr(JSON.generate(body), "payload")
    end
  end

  module HandleLifecycle
    def self.make_finalizer(api, close_sym, box)
      proc do
        handle = box[0]
        box[0] = nil
        api[close_sym].call(handle) if handle
      end
    end

    def init_handle(api, handle, close_sym, handle_kind)
      Native.check_handle(handle, handle_kind)
      @api = api
      @close_sym = close_sym
      @handle_kind = handle_kind
      @mutex = Mutex.new
      @cond = ConditionVariable.new
      @readers = 0
      @closing = false
      @handle_box = [handle]
      ObjectSpace.define_finalizer(self, HandleLifecycle.make_finalizer(api, close_sym, @handle_box))
    end

    def close
      handle = @mutex.synchronize do
        @closing = true
        @cond.wait(@mutex) while @readers > 0
        h = @handle_box[0]
        @handle_box[0] = nil
        h
      end
      ObjectSpace.undefine_finalizer(self)
      @api[@close_sym].call(handle) if handle
    end

    private

    # dup and clone must never share the finalizer box with independent
    # reader bookkeeping. Each public wrapper owns one native handle.
    def initialize_copy(_other)
      ObjectSpace.undefine_finalizer(self)
      raise TypeError, "cannot copy a Tocolo #{@handle_kind}"
    end

    def with_handle
      h = @mutex.synchronize do
        raise Error, "closed #{@handle_kind}" if @closing || !@handle_box[0]

        @readers += 1
        @handle_box[0]
      end
      begin
        yield h
      ensure
        @mutex.synchronize do
          @readers -= 1
          @cond.broadcast if @readers.zero? && @closing
        end
      end
    end
  end

  def self.models(library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:models].call)
  end

  def self.model_info(id, library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:model_info].call(Native.cstr(id, "model")))
  end

  def self.artifacts(library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:artifacts].call)
  end

  def self.compare_text(models, text, cache: nil, exact_text: false, output_tokens: 0, cache_read_tokens: 0, batch_pricing: false, sort_by_cost: false, only_fitting: false, prices: nil, library: nil)
    api = Native.load(library)
    utf8 = Native.utf8_str(text, "text")
    payload = Native.compare_payload(models, nil, nil, cache: cache, exact_text: exact_text, output_tokens: output_tokens, cache_read_tokens: cache_read_tokens, batch_pricing: batch_pricing, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
    Native.read_json(api, api[:compare_text].call(utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, payload))
  end

  def self.compare_request(models, request, cache: nil, exact_text: false, output_tokens: 0, cache_read_tokens: 0, batch_pricing: false, sort_by_cost: false, only_fitting: false, prices: nil, library: nil)
    api = Native.load(library)
    payload = Native.compare_payload(models, :request, request, cache: cache, exact_text: exact_text, output_tokens: output_tokens, cache_read_tokens: cache_read_tokens, batch_pricing: batch_pricing, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
    Native.read_json(api, api[:compare].call(payload))
  end

  class StreamCounter
    include HandleLifecycle

    def initialize(api, handle)
      init_handle(api, handle, :stream_close, "stream")
    end

    def push(delta)
      utf8 = Native.utf8_str(delta, "delta")
      with_handle do |h|
        out = Native.u64_scratch
        err = @api[:stream_push].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, out)
        Native.check_err(@api, err)
        out[0, 8].unpack1(Native::U64_PACK)
      end
    end

    def push_bytes(chunk)
      bytes = Native.bin_str(chunk, "chunk")
      with_handle do |h|
        out = Native.u64_scratch
        err = @api[:stream_push_bytes].call(h, bytes.empty? ? Fiddle::NULL : bytes, bytes.bytesize, out)
        Native.check_err(@api, err)
        out[0, 8].unpack1(Native::U64_PACK)
      end
    end

    def feed(delta)
      utf8 = Native.utf8_str(delta, "delta")
      with_handle do |h|
        err = @api[:stream_feed].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize)
        Native.check_err(@api, err)
      end
      self
    end

    def feed_bytes(chunk)
      bytes = Native.bin_str(chunk, "chunk")
      with_handle do |h|
        err = @api[:stream_feed_bytes].call(h, bytes.empty? ? Fiddle::NULL : bytes, bytes.bytesize)
        Native.check_err(@api, err)
      end
      self
    end

    def reset
      with_handle { |h| Native.check_err(@api, @api[:stream_reset].call(h)) }
      self
    end

    def tokens
      with_handle do |h|
        out = Native.u64_scratch
        Native.check_err(@api, @api[:stream_tokens].call(h, out))
        out[0, 8].unpack1(Native::U64_PACK)
      end
    end

    def counters
      with_handle do |h|
        tb = Native.u64_scratch
        cc = Native.u64_scratch2
        Native.check_err(@api, @api[:stream_counters].call(h, tb, cc))
        { "total_bytes" => tb[0, 8].unpack1(Native::U64_PACK), "chunk_count" => cc[0, 8].unpack1(Native::U64_PACK) }
      end
    end

    def stats
      with_handle { |h| Native.read_json(@api, @api[:stream_stats].call(h)) }
    end

    def cost(prices: nil)
      ptr = prices.nil? ? Fiddle::NULL : Native.cstr(JSON.generate(prices), "prices")
      with_handle { |h| Native.read_json(@api, @api[:stream_cost].call(h, ptr)) }
    end

    def cost_with_input(input_tokens, prices: nil)
      unless input_tokens.is_a?(Integer) && input_tokens >= 0 && input_tokens <= 0xFFFFFFFFFFFFFFFF
        raise Error, "input_tokens must be an integer in 0..=2**64-1"
      end

      ptr = prices.nil? ? Fiddle::NULL : Native.cstr(JSON.generate(prices), "prices")
      with_handle { |h| Native.read_json(@api, @api[:stream_cost_with_input].call(h, input_tokens, ptr)) }
    end

    def finish
      with_handle { |h| Native.read_json(@api, @api[:stream_finish].call(h)) }
    end
  end

  class Counter
    include HandleLifecycle

    def self.open(model, cache: nil, exact_text: false, library: nil)
      counter = new(model, cache: cache, exact_text: exact_text, library: library)
      return counter unless block_given?

      begin
        yield counter
      ensure
        counter.close
      end
    end

    def self.from_artifact_bytes(model, data, exact_text: false, library: nil)
      api = Native.load(library)
      strict = Native.bool_flag(exact_text, "exact_text")
      m = Native.cstr(model, "model")
      bytes = Native.bin_str(data, "data")
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      handle = begin
        err = api[:open_artifact].call(m, bytes.empty? ? Fiddle::NULL : bytes, bytes.bytesize, strict, out)
        Native.check_err(api, err)
        Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "counter")
      ensure
        Fiddle.free(out)
      end
      counter = new(model, _api: api, _handle: handle)
      return counter unless block_given?

      begin
        yield counter
      ensure
        counter.close
      end
    end

    def self.from_tokenizer_bytes(name, format, data, pattern: nil, library: nil)
      api = Native.load(library)
      n = Native.cstr(name, "name")
      f = Native.cstr(format, "format")
      p = pattern.nil? ? Fiddle::NULL : Native.cstr(pattern, "pattern")
      bytes = Native.bin_str(data, "data")
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      handle = begin
        err = api[:open_tokenizer_bytes].call(n, f, p, bytes.empty? ? Fiddle::NULL : bytes, bytes.bytesize, out)
        Native.check_err(api, err)
        Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "counter")
      ensure
        Fiddle.free(out)
      end
      counter = new(name, _api: api, _handle: handle)
      return counter unless block_given?

      begin
        yield counter
      ensure
        counter.close
      end
    end

    def self.from_tokenizer_file(name, format, path, pattern: nil, library: nil)
      api = Native.load(library)
      n = Native.cstr(name, "name")
      f = Native.cstr(format, "format")
      p = pattern.nil? ? Fiddle::NULL : Native.cstr(pattern, "pattern")
      fp = Native.path_str(path, "path")
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      handle = begin
        err = api[:open_tokenizer_file].call(n, f, p, fp, out)
        Native.check_err(api, err)
        Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "counter")
      ensure
        Fiddle.free(out)
      end
      counter = new(name, _api: api, _handle: handle)
      return counter unless block_given?

      begin
        yield counter
      ensure
        counter.close
      end
    end

    def initialize(model, cache: nil, exact_text: false, library: nil, _api: nil, _handle: nil)
      if _api && _handle
        api = _api
        handle = Native.check_handle(_handle, "counter")
      else
        api = Native.load(library)
        strict = Native.bool_flag(exact_text, "exact_text")
        m = Native.cstr(model, "model")
        c = cache.nil? ? Fiddle::NULL : Native.path_str(cache, "cache")
        out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
        begin
          err = api[:open].call(m, c, strict, out)
          Native.check_err(api, err)
          handle = Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "counter")
        ensure
          Fiddle.free(out)
        end
      end
      init_handle(api, handle, :close, "counter")
      info = with_handle { |h| Native.read_json(@api, @api[:counter_info].call(h)) }
      @quality = info["quality"].freeze
      @unit = (info["unit"] || "tokens").freeze
      @method = info["method"].freeze
    end

    def count(request)
      payload = Native.cstr(JSON.generate(request), "request")
      with_handle { |h| Native.read_json(@api, @api[:count].call(h, payload)) }
    end

    def text(str, calibration: nil)
      return count({ op: "text", text: Native.utf8_str(str, "text"), calibration: calibration }) unless calibration.nil?

      { "tokens" => text_tokens(str), "quality" => @quality, "unit" => @unit, "method" => @method }
    end

    def text_tokens(str)
      utf8 = Native.utf8_str(str, "text")
      with_handle do |h|
        out = Native.u64_scratch
        err = @api[:text_tokens].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, out)
        Native.check_err(@api, err)
        out[0, 8].unpack1(Native::U64_PACK)
      end
    end

    # Count one completely formatted query/document pair before truncation.
    def rerank_pair(query, document)
      q = Native.utf8_str(query, "query")
      d = Native.utf8_str(document, "document")
      with_handle do |h|
        raise Error, "rerank_pair requires a newer Tocolo native library" unless @api[:rerank_pair]

        Native.read_json(@api, @api[:rerank_pair].call(
          h, q.empty? ? Fiddle::NULL : q, q.bytesize, d.empty? ? Fiddle::NULL : d, d.bytesize
        ))
      end
    end

    # Reuse work across edits. Pass "" to clear the bounded document cache.
    def recount(str)
      return text(str) unless @api[:recount]

      utf8 = Native.utf8_str(str, "text")
      with_handle do |h|
        Native.read_json(@api, @api[:recount].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize))
      end
    end

    def text_batch(texts)
      # Compute offsets from the bytes actually appended, before taking a
      # lease. Enumerator and String hooks can run arbitrary Ruby code.
      joined = String.new(encoding: Encoding::UTF_8)
      ends = []
      Native.array_arg(texts, "texts").each do |item|
        joined << Native.utf8_str_unfrozen(item, "text")
        ends << joined.bytesize
      end
      joined.freeze
      with_handle do |h|
        return [] if ends.empty?

        ends_pack = ends.pack(Native::SIZE_T_PACK)
        ends_buf = nil
        out = nil
        begin
          ends_buf = Fiddle::Pointer.malloc(ends_pack.bytesize)
          out = Fiddle::Pointer.malloc(ends.length * 8)
          ends_buf[0, ends_pack.bytesize] = ends_pack
          data_ptr = joined.empty? ? Fiddle::NULL : joined
          err = @api[:text_batch].call(h, data_ptr, joined.bytesize, ends_buf, ends.length, out)
          Native.check_err(@api, err)
          out[0, ends.length * 8].unpack(Native::U64_ARRAY_PACK)
        ensure
          Fiddle.free(ends_buf) if ends_buf
          Fiddle.free(out) if out
        end
      end
    end

    def text_with_special(str, special = "default")
      mode = Native::SPECIAL_MODES[special.to_s]
      raise Error, "invalid special mode: #{special.inspect}" if mode.nil?

      utf8 = Native.utf8_str(str, "text")
      tokens = with_handle do |h|
        out = Native.u64_scratch
        Native.check_err(@api, @api[:text_tokens_with_special].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, mode, out))
        out[0, 8].unpack1(Native::U64_PACK)
      end
      method = case mode
               when 0 then @method
               when 1 then "ordinary:#{@method}"
               else "allow_special:#{@method}"
               end
      { "tokens" => tokens, "quality" => @quality, "unit" => @unit, "method" => method }
    end

    def estimate_sampled(str, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      utf8 = Native.utf8_str(str, "text")
      opts = Native.cstr(JSON.generate(sample_options(max_relative_error, window_bytes, min_strata, max_strata, max_sample_fraction)), "options")
      with_handle do |h|
        Native.read_json(@api, @api[:estimate_sampled].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, opts))
      end
    end

    def estimate_file_sampled(path, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      count({
        op: "estimate_file_sampled",
        path: Native.path_str(path, "path"),
        options: sample_options(max_relative_error, window_bytes, min_strata, max_strata, max_sample_fraction)
      })
    end

    def check_context_sampled(str, reserved_output = 0, limits: nil, provisional: false, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      utf8 = Native.utf8_str(str, "text")
      reserved = Native.u64_arg(reserved_output, "reserved_output")
      flag = Native.bool_flag(provisional, "provisional")
      opts = Native.cstr(JSON.generate({
        limits: limits,
        options: sample_options(max_relative_error, window_bytes, min_strata, max_strata, max_sample_fraction)
      }), "options")
      with_handle do |h|
        Native.read_json(@api, @api[:check_context_sampled].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, reserved, flag, opts))
      end
    end

    def fits(str, budget)
      utf8 = Native.utf8_str(str, "text")
      b = Native.u64_arg(budget, "budget")
      with_handle do |h|
        out = Native.u64_scratch
        Native.check_err(@api, @api[:fits].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, b, out))
        out[0, 1].unpack1("C") != 0
      end
    end

    def truncate(str, budget)
      utf8 = Native.utf8_str(str, "text")
      b = Native.u64_arg(budget, "budget")
      n = with_handle do |h|
        out = Native.size_scratch
        Native.check_err(@api, @api[:truncate_byte_len].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, b, out))
        out[0, Fiddle::SIZEOF_SIZE_T].unpack1(Native::SIZE_T_SINGLE_PACK)
      end
      return +utf8 if n == utf8.bytesize
      return +"" if n.zero?

      utf8.byteslice(0, n)
    end

    def chunks(str, budget)
      utf8 = Native.utf8_str(str, "text")
      b = Native.u64_arg(budget, "budget")
      ends = with_handle do |h|
        ptr_box = Native.ptr_scratch
        cnt_box = Native.size_scratch
        err = @api[:chunks_ends].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, b, ptr_box, cnt_box)
        arr_addr = ptr_box[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)
        arr_ptr = arr_addr.zero? ? nil : Fiddle::Pointer.new(arr_addr)
        begin
          Native.check_err(@api, err)
          n = cnt_box[0, Fiddle::SIZEOF_SIZE_T].unpack1(Native::SIZE_T_SINGLE_PACK)
          n.zero? ? [] : arr_ptr[0, n * 8].unpack(Native::U64_ARRAY_PACK)
        ensure
          @api[:free_u64_array].call(arr_ptr) if arr_ptr
        end
      end
      return [] if ends.empty?
      return [+utf8] if ends.length == 1 && ends[0] == utf8.bytesize

      out = Array.new(ends.length)
      prev = 0
      ends.each_with_index do |e, i|
        out[i] = utf8.byteslice(prev, e - prev)
        prev = e
      end
      out
    end

    def chunk_with(str, max_tokens:, overlap_tokens: 0, boundary: "token")
      utf8 = Native.utf8_str(str, "text")
      mt = Native.u64_arg(max_tokens, "max_tokens")
      ov = Native.u64_arg(overlap_tokens, "overlap_tokens")
      b_code = Native::CHUNK_BOUNDARIES[boundary.to_s]
      raise Error, "invalid boundary: #{boundary.inspect}" if b_code.nil?

      vals = with_handle do |h|
        ptr_box = Native.ptr_scratch
        cnt_box = Native.size_scratch
        err = @api[:chunk_with_meta].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, mt, ov, b_code, ptr_box, cnt_box)
        arr_addr = ptr_box[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)
        arr_ptr = arr_addr.zero? ? nil : Fiddle::Pointer.new(arr_addr)
        begin
          Native.check_err(@api, err)
          n = cnt_box[0, Fiddle::SIZEOF_SIZE_T].unpack1(Native::SIZE_T_SINGLE_PACK)
          n.zero? ? [] : arr_ptr[0, n * 24].unpack(Native::U64_ARRAY_PACK)
        ensure
          @api[:free_u64_array].call(arr_ptr) if arr_ptr
        end
      end
      n = vals.length / 3
      out = Array.new(n)
      i = 0
      while i < n
        s = vals[i * 3]
        e = vals[i * 3 + 1]
        t = vals[i * 3 + 2]
        out[i] = {
          "text" => (s.zero? && e == utf8.bytesize) ? +utf8 : utf8.byteslice(s, e - s),
          "start_byte" => s,
          "end_byte" => e,
          "tokens" => t
        }
        i += 1
      end
      out
    end

    def token_spans(str)
      utf8 = Native.utf8_str(str, "text")
      vals = with_handle do |h|
        ptr_box = Native.ptr_scratch
        cnt_box = Native.size_scratch
        err = @api[:token_spans].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, ptr_box, cnt_box)
        arr_addr = ptr_box[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)
        arr_ptr = arr_addr.zero? ? nil : Fiddle::Pointer.new(arr_addr)
        begin
          Native.check_err(@api, err)
          n = cnt_box[0, Fiddle::SIZEOF_SIZE_T].unpack1(Native::SIZE_T_SINGLE_PACK)
          n.zero? ? [] : arr_ptr[0, n * 16].unpack(Native::U64_ARRAY_PACK)
        ensure
          @api[:free_u64_array].call(arr_ptr) if arr_ptr
        end
      end
      n = vals.length / 2
      out = Array.new(n)
      i = 0
      while i < n
        out[i] = [vals[i * 2], vals[i * 2 + 1]]
        i += 1
      end
      out
    end

    def user_message(str, calibration: nil)
      req = { op: "user_message", text: Native.utf8_str(str, "text") }
      req[:calibration] = calibration unless calibration.nil?
      count(req)
    end

    def speech_request(str, voice)
      count({ op: "speech_request", text: Native.utf8_str(str, "text"), voice: Native.cstr(voice, "voice") })
    end

    def chat(request)
      count({ op: "chat", request: request })
    end

    def chat_detailed(request)
      count({ op: "chat_detailed", request: request })
    end

    def openai_responses(request, prior_tokens: nil)
      req = { op: "openai_responses", request: request }
      req[:prior_tokens] = prior_tokens unless prior_tokens.nil?
      count(req)
    end

    def anthropic_messages(request)
      count({ op: "anthropic_messages", request: request })
    end

    def anthropic_messages_detailed(request)
      count({ op: "anthropic_messages_detailed", request: request })
    end

    def gemini_request(request, cached_tokens: nil)
      req = { op: "gemini_request", request: request }
      req[:cached_tokens] = cached_tokens unless cached_tokens.nil?
      count(req)
    end

    def gemini_request_detailed(request, cached_tokens: nil)
      req = { op: "gemini_request_detailed", request: request }
      req[:cached_tokens] = cached_tokens unless cached_tokens.nil?
      count(req)
    end

    def count_request(request)
      count({ op: "count_request", request: request })
    end

    def profile_request(request, prices: nil)
      count({ op: "profile_request", request: request, prices: prices })
    end

    def count_requests_batch(requests)
      count({ op: "count_requests_batch", requests: Native.array_arg(requests, "requests") })
    end

    def trim_request(request, max_tokens:, reserved_output: 0, strategy: "drop_oldest", preserve_tool_pairs: true, truncate_last: false)
      count({
        op: "trim_request",
        request: request,
        options: {
          max_tokens: max_tokens,
          reserved_output: reserved_output,
          strategy: strategy,
          preserve_tool_pairs: preserve_tool_pairs,
          truncate_last: truncate_last
        }
      })
    end

    def trim_requests_batch(requests, max_tokens:, reserved_output: 0, strategy: "drop_oldest", preserve_tool_pairs: true, truncate_last: false)
      count({
        op: "trim_requests_batch",
        requests: Native.array_arg(requests, "requests"),
        options: {
          max_tokens: max_tokens,
          reserved_output: reserved_output,
          strategy: strategy,
          preserve_tool_pairs: preserve_tool_pairs,
          truncate_last: truncate_last
        }
      })
    end

    def check_context(input_tokens, reserved_output = 0, limits: nil)
      count({ op: "check_context", input_tokens: input_tokens, reserved_output: reserved_output, limits: limits })
    end

    def currency_cost(usage, pricing)
      count({ op: "currency_cost", usage: usage, pricing: pricing })
    end

    def cost(usage, prices: nil)
      count({ op: "cost", usage: usage, prices: prices })
    end

    def plan_batch(tokens, max_tokens:, max_items:, overhead_tokens: 0, order: "input")
      count({
        op: "plan_batch",
        tokens: Native.array_arg(tokens, "tokens"),
        planner: { max_tokens: max_tokens, max_items: max_items, overhead_tokens: overhead_tokens },
        order: order
      })
    end

    def plan_batch_with_costs(tokens, costs_trillionths, max_cost_trillionths, max_tokens:, max_items:, overhead_tokens: 0, order: "input")
      count({
        op: "plan_batch_with_costs",
        tokens: Native.array_arg(tokens, "tokens"),
        costs_trillionths: Native.array_arg(costs_trillionths, "costs_trillionths").map(&:to_s),
        max_cost_trillionths: max_cost_trillionths.to_s,
        planner: { max_tokens: max_tokens, max_items: max_items, overhead_tokens: overhead_tokens },
        order: order
      })
    end

    def image(width, height, detail: "auto")
      count({ op: "image", width: width, height: height, detail: detail })
    end

    def image_file(path, detail: "auto")
      count({ op: "image_file", path: Native.path_str(path, "path"), detail: detail })
    end

    def image_bytes(data, detail: "auto")
      media_bytes(data, { op: "image", detail: detail })
    end

    def audio(frames, sample_rate, direction, allow_resample: false)
      count({ op: "audio", frames: frames, sample_rate: sample_rate, direction: direction, allow_resample: allow_resample })
    end

    def audio_file(path, direction, allow_resample: false)
      count({ op: "audio_file", path: Native.path_str(path, "path"), direction: direction, allow_resample: allow_resample })
    end

    def audio_bytes(data, direction, allow_resample: false)
      media_bytes(data, { op: "audio", direction: direction, allow_resample: allow_resample })
    end

    def wav_file(path, direction)
      count({ op: "wav_file", path: Native.path_str(path, "path"), direction: direction })
    end

    def wav_bytes(data, direction)
      media_bytes(data, { op: "wav", direction: direction })
    end

    def pdf_file(path)
      count({ op: "pdf_file", path: Native.path_str(path, "path") })
    end

    def pdf_bytes(data)
      media_bytes(data, { op: "pdf" })
    end

    def video(duration_ms, fps: nil, width: nil, height: nil, detail: "auto")
      req = { op: "video", duration_ms: duration_ms, detail: detail }
      req[:fps] = fps unless fps.nil?
      req[:width] = width unless width.nil?
      req[:height] = height unless height.nil?
      count(req)
    end

    def stream
      ptr = with_handle do |h|
        out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
        begin
          Native.check_err(@api, @api[:stream_new].call(h, out))
          Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "stream")
        ensure
          Fiddle.free(out)
        end
      end
      s = StreamCounter.new(@api, ptr)
      return s unless block_given?

      begin
        yield s
      ensure
        s.close
      end
    end

    private

    def media_bytes(data, options)
      bytes = Native.bin_str(data, "data")
      opts = Native.cstr(JSON.generate(options), "options")
      with_handle do |h|
        ptr = bytes.empty? ? Fiddle::NULL : bytes
        Native.read_json(@api, @api[:media].call(h, ptr, bytes.bytesize, opts))
      end
    end

    def sample_options(max_relative_error, window_bytes, min_strata, max_strata, max_sample_fraction)
      {
        max_relative_error: max_relative_error,
        window_bytes: window_bytes,
        min_strata: min_strata,
        max_strata: max_strata,
        max_sample_fraction: max_sample_fraction
      }
    end
  end

  class CounterPool
    include HandleLifecycle

    def self.open(cache, library: nil)
      pool = new(cache, library: library)
      return pool unless block_given?

      begin
        yield pool
      ensure
        pool.close
      end
    end

    def initialize(cache, library: nil)
      api = Native.load(library)
      c = Native.path_str(cache, "cache")
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      begin
        Native.check_err(api, api[:pool_new].call(c, out))
        handle = Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "pool")
      ensure
        Fiddle.free(out)
      end
      init_handle(api, handle, :pool_close, "pool")
    end

    def open(model, exact_text: false)
      m = Native.cstr(model, "model")
      strict = Native.bool_flag(exact_text, "exact_text")
      ptr = with_handle do |h|
        out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
        begin
          Native.check_err(@api, @api[:pool_open].call(h, m, strict, out))
          Native.check_handle(Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Native::VOIDP_PACK)), "counter")
        ensure
          Fiddle.free(out)
        end
      end
      counter = Counter.new(model, _api: @api, _handle: ptr)
      return counter unless block_given?

      begin
        yield counter
      ensure
        counter.close
      end
    end

    def len
      with_handle do |h|
        out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_SIZE_T)
        begin
          Native.check_err(@api, @api[:pool_len].call(h, out))
          out[0, Fiddle::SIZEOF_SIZE_T].unpack1(Fiddle::SIZEOF_SIZE_T == 8 ? "Q" : "L")
        ensure
          Fiddle.free(out)
        end
      end
    end
    alias size len
    alias length len

    def preload(models, exact_text: false)
      strict = Native.bool_flag(exact_text, "exact_text")
      payload = Native.cstr(JSON.generate(Native.array_arg(models, "models").map { |m| Native.cstr(m, "model") }), "models")
      with_handle { |h| Native.check_err(@api, @api[:pool_preload].call(h, payload, strict)) }
      self
    end

    def evict(model)
      m = Native.cstr(model, "model")
      with_handle do |h|
        out = Fiddle::Pointer.malloc(1)
        begin
          Native.check_err(@api, @api[:pool_evict].call(h, m, out))
          out[0, 1].unpack1("C") != 0
        ensure
          Fiddle.free(out)
        end
      end
    end

    def clear
      with_handle { |h| Native.check_err(@api, @api[:pool_clear].call(h)) }
      self
    end

    def compare_text(models, text, exact_text: false, output_tokens: 0, cache_read_tokens: 0, batch_pricing: false, sort_by_cost: false, only_fitting: false, prices: nil)
      utf8 = Native.utf8_str(text, "text")
      payload = Native.compare_payload(models, nil, nil, cache: nil, exact_text: exact_text, output_tokens: output_tokens, cache_read_tokens: cache_read_tokens, batch_pricing: batch_pricing, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
      with_handle { |h| Native.read_json(@api, @api[:pool_compare_text].call(h, utf8.empty? ? Fiddle::NULL : utf8, utf8.bytesize, payload)) }
    end

    def compare_request(models, request, exact_text: false, output_tokens: 0, cache_read_tokens: 0, batch_pricing: false, sort_by_cost: false, only_fitting: false, prices: nil)
      payload = Native.compare_payload(models, :request, request, cache: nil, exact_text: exact_text, output_tokens: output_tokens, cache_read_tokens: cache_read_tokens, batch_pricing: batch_pricing, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
      with_handle { |h| Native.read_json(@api, @api[:pool_compare].call(h, payload)) }
    end
  end
end
