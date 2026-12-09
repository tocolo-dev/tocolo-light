# frozen_string_literal: true

require "fiddle"
require "json"
require "rbconfig"

# Zero-dependency Ruby bindings for Lexcount over the `lexcount_v2_*` C ABI.
module Lexcount
  class Error < StandardError; end

  module Native
    def self.load(library = nil)
      path = library || ENV["LEXCOUNT_LIBRARY"] || ENV["LEXCOUNT_LIB"] || default_library_path
      path = File.expand_path(path) if File.exist?(path)
      lib = Fiddle.dlopen(path)
      {
        abi_version: Fiddle::Function.new(lib["lexcount_v2_abi_version"], [], -Fiddle::TYPE_INT),
        open: Fiddle::Function.new(lib["lexcount_v2_open"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_CHAR, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        close: Fiddle::Function.new(lib["lexcount_v2_close"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOID),
        counter_info: Fiddle::Function.new(lib["lexcount_v2_counter_info"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        count: Fiddle::Function.new(lib["lexcount_v2_count"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        text_tokens: Fiddle::Function.new(lib["lexcount_v2_text_tokens"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_SIZE_T, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        text_batch: Fiddle::Function.new(lib["lexcount_v2_text_batch"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_SIZE_T, Fiddle::TYPE_VOIDP, Fiddle::TYPE_SIZE_T, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        compare: Fiddle::Function.new(lib["lexcount_v2_compare"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        pool_new: Fiddle::Function.new(lib["lexcount_v2_pool_new"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        pool_open: Fiddle::Function.new(lib["lexcount_v2_pool_open"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_CHAR, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        pool_compare: Fiddle::Function.new(lib["lexcount_v2_pool_compare"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        pool_close: Fiddle::Function.new(lib["lexcount_v2_pool_close"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOID),
        stream_new: Fiddle::Function.new(lib["lexcount_v2_stream_new"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_push: Fiddle::Function.new(lib["lexcount_v2_stream_push"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_SIZE_T, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_tokens: Fiddle::Function.new(lib["lexcount_v2_stream_tokens"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_stats: Fiddle::Function.new(lib["lexcount_v2_stream_stats"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_cost: Fiddle::Function.new(lib["lexcount_v2_stream_cost"], [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_finish: Fiddle::Function.new(lib["lexcount_v2_stream_finish"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        stream_close: Fiddle::Function.new(lib["lexcount_v2_stream_close"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOID),
        models: Fiddle::Function.new(lib["lexcount_v2_models"], [], Fiddle::TYPE_VOIDP),
        model_info: Fiddle::Function.new(lib["lexcount_v2_model_info"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOIDP),
        artifacts: Fiddle::Function.new(lib["lexcount_v2_artifacts"], [], Fiddle::TYPE_VOIDP),
        free: Fiddle::Function.new(lib["lexcount_v2_free"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_VOID)
      }
    end

    def self.default_library_path
      ext = case RbConfig::CONFIG["host_os"]
            when /darwin/ then "dylib"
            when /mswin|mingw|cygwin/ then "dll"
            else "so"
            end
      File.expand_path("../../../target/release/liblexcount.#{ext}", __dir__)
    end

    def self.read_json(api, ptr)
      raise Error, "lexcount returned NULL" if ptr.null?

      raw = ptr.to_s
      api[:free].call(ptr)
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

    def self.compare_payload(models, input_key, value, cache:, exact_text:, output_tokens:, sort_by_cost:, only_fitting:, prices:)
      body = {
        models: models.to_a,
        input_key => value,
        exact_text: exact_text,
        output_tokens: output_tokens,
        sort_by_cost: sort_by_cost,
        only_fitting: only_fitting,
        prices: prices
      }
      body[:cache] = cache unless cache.nil?
      JSON.generate(body)
    end
  end

  module HandleLifecycle
    def close
      return unless @handle

      @api[@close_sym].call(@handle)
      @handle = nil
    end

    private

    def live
      raise Error, "closed #{@handle_kind}" unless @handle

      @handle
    end
  end

  def self.models(library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:models].call)
  end

  def self.model_info(id, library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:model_info].call(id.encode("UTF-8")))
  end

  def self.artifacts(library: nil)
    api = Native.load(library)
    Native.read_json(api, api[:artifacts].call)
  end

  def self.compare_text(models, text, cache: nil, exact_text: false, output_tokens: 0, sort_by_cost: false, only_fitting: false, prices: nil, library: nil)
    api = Native.load(library)
    payload = Native.compare_payload(models, :text, text.encode("UTF-8"), cache: cache, exact_text: exact_text, output_tokens: output_tokens, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
    Native.read_json(api, api[:compare].call(payload))
  end

  def self.compare_request(models, request, cache: nil, exact_text: false, output_tokens: 0, sort_by_cost: false, only_fitting: false, prices: nil, library: nil)
    api = Native.load(library)
    payload = Native.compare_payload(models, :request, request, cache: cache, exact_text: exact_text, output_tokens: output_tokens, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
    Native.read_json(api, api[:compare].call(payload))
  end

  class StreamCounter
    include HandleLifecycle

    def initialize(api, handle)
      @api = api
      @handle = handle
      @close_sym = :stream_close
      @handle_kind = "stream"
    end

    def push(delta)
      utf8 = delta.encode("UTF-8")
      out = Fiddle::Pointer.malloc(8)
      begin
        err = @api[:stream_push].call(live, utf8.empty? ? Fiddle::NULL : Fiddle::Pointer[utf8], utf8.bytesize, out)
        Native.check_err(@api, err)
        out[0, 8].unpack1("Q<")
      ensure
        Fiddle.free(out)
      end
    end

    def tokens
      out = Fiddle::Pointer.malloc(8)
      begin
        Native.check_err(@api, @api[:stream_tokens].call(live, out))
        out[0, 8].unpack1("Q<")
      ensure
        Fiddle.free(out)
      end
    end

    def stats
      Native.read_json(@api, @api[:stream_stats].call(live))
    end

    def cost(prices: nil)
      ptr = prices ? JSON.generate(prices) : Fiddle::NULL
      Native.read_json(@api, @api[:stream_cost].call(live, ptr))
    end

    def finish
      Native.read_json(@api, @api[:stream_finish].call(live))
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

    def initialize(model, cache: nil, exact_text: false, library: nil, _api: nil, _handle: nil)
      if _api && _handle
        @api = _api
        @handle = _handle
      else
        @api = Native.load(library)
        out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
        begin
          err = @api[:open].call(model.encode("UTF-8"), cache ? cache.encode("UTF-8") : Fiddle::NULL, exact_text ? 1 : 0, out)
          Native.check_err(@api, err)
          @handle = Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Fiddle::SIZEOF_VOIDP == 8 ? "Q<" : "L<"))
        ensure
          Fiddle.free(out)
        end
      end
      @close_sym = :close
      @handle_kind = "counter"
      info = Native.read_json(@api, @api[:counter_info].call(@handle))
      @quality = info["quality"]
      @method = info["method"]
    end

    def count(request)
      Native.read_json(@api, @api[:count].call(live, JSON.generate(request)))
    end

    def text(str)
      utf8 = str.encode("UTF-8")
      out = Fiddle::Pointer.malloc(8)
      begin
        err = @api[:text_tokens].call(live, utf8.empty? ? Fiddle::NULL : Fiddle::Pointer[utf8], utf8.bytesize, out)
        Native.check_err(@api, err)
        { "tokens" => out[0, 8].unpack1("Q<"), "quality" => @quality, "method" => @method }
      ensure
        Fiddle.free(out)
      end
    end

    def text_batch(texts)
      items = texts.map { |s| s.encode("UTF-8") }
      return [] if items.empty?

      joined = items.join
      ends = []
      acc = 0
      items.each { |s| acc += s.bytesize; ends << acc }
      ends_pack = ends.pack(Fiddle::SIZEOF_SIZE_T == 8 ? "Q<*" : "L<*")
      out = Fiddle::Pointer.malloc(items.length * 8)
      begin
        data_ptr = joined.empty? ? Fiddle::NULL : Fiddle::Pointer[joined]
        err = @api[:text_batch].call(live, data_ptr, joined.bytesize, Fiddle::Pointer[ends_pack], items.length, out)
        Native.check_err(@api, err)
        out[0, items.length * 8].unpack("Q<*")
      ensure
        Fiddle.free(out)
      end
    end

    def text_with_special(str, special = "default")
      count({ op: "text_with_special", text: str, special: special })
    end

    def estimate_sampled(str, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      count({
        op: "estimate_sampled",
        text: str,
        options: {
          max_relative_error: max_relative_error,
          window_bytes: window_bytes,
          min_strata: min_strata,
          max_strata: max_strata,
          max_sample_fraction: max_sample_fraction
        }
      })
    end

    def estimate_file_sampled(path, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      count({
        op: "estimate_file_sampled",
        path: path.to_s,
        options: {
          max_relative_error: max_relative_error,
          window_bytes: window_bytes,
          min_strata: min_strata,
          max_strata: max_strata,
          max_sample_fraction: max_sample_fraction
        }
      })
    end

    def check_context_sampled(str, reserved_output = 0, limits: nil, max_relative_error: 0.01, window_bytes: 1024, min_strata: 32, max_strata: 1024, max_sample_fraction: 0.25)
      count({
        op: "check_context_sampled",
        text: str,
        reserved_output: reserved_output,
        limits: limits,
        options: {
          max_relative_error: max_relative_error,
          window_bytes: window_bytes,
          min_strata: min_strata,
          max_strata: max_strata,
          max_sample_fraction: max_sample_fraction
        }
      })
    end

    def fits(str, budget)
      count({ op: "fits", text: str, budget: budget })
    end

    def truncate(str, budget)
      count({ op: "truncate", text: str, budget: budget })
    end

    def chunks(str, budget)
      count({ op: "chunks", text: str, budget: budget })
    end

    def chunk_with(str, max_tokens:, overlap_tokens: 0, boundary: "token")
      count({ op: "chunk_with", text: str, options: { max_tokens: max_tokens, overlap_tokens: overlap_tokens, boundary: boundary } })
    end

    def token_spans(str)
      count({ op: "token_spans", text: str })
    end

    def count_request(request)
      count({ op: "count_request", request: request })
    end

    def profile_request(request, prices: nil)
      count({ op: "profile_request", request: request, prices: prices })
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

    def check_context(input_tokens, reserved_output = 0, limits: nil)
      count({ op: "check_context", input_tokens: input_tokens, reserved_output: reserved_output, limits: limits })
    end

    def cost(usage, prices: nil)
      count({ op: "cost", usage: usage, prices: prices })
    end

    def stream
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      begin
        Native.check_err(@api, @api[:stream_new].call(live, out))
        ptr = Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Fiddle::SIZEOF_VOIDP == 8 ? "Q<" : "L<"))
      ensure
        Fiddle.free(out)
      end
      s = StreamCounter.new(@api, ptr)
      return s unless block_given?

      begin
        yield s
      ensure
        s.close
      end
    end
  end

  class CounterPool
    include HandleLifecycle

    def initialize(cache, library: nil)
      @api = Native.load(library)
      @close_sym = :pool_close
      @handle_kind = "pool"
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      begin
        Native.check_err(@api, @api[:pool_new].call(cache.encode("UTF-8"), out))
        @handle = Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Fiddle::SIZEOF_VOIDP == 8 ? "Q<" : "L<"))
      ensure
        Fiddle.free(out)
      end
    end

    def open(model, exact_text: false)
      out = Fiddle::Pointer.malloc(Fiddle::SIZEOF_VOIDP)
      begin
        Native.check_err(@api, @api[:pool_open].call(live, model.encode("UTF-8"), exact_text ? 1 : 0, out))
        ptr = Fiddle::Pointer.new(out[0, Fiddle::SIZEOF_VOIDP].unpack1(Fiddle::SIZEOF_VOIDP == 8 ? "Q<" : "L<"))
      ensure
        Fiddle.free(out)
      end
      Counter.new(model, _api: @api, _handle: ptr)
    end

    def compare_text(models, text, exact_text: false, output_tokens: 0, sort_by_cost: false, only_fitting: false, prices: nil)
      payload = Native.compare_payload(models, :text, text.encode("UTF-8"), cache: nil, exact_text: exact_text, output_tokens: output_tokens, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
      Native.read_json(@api, @api[:pool_compare].call(live, payload))
    end

    def compare_request(models, request, exact_text: false, output_tokens: 0, sort_by_cost: false, only_fitting: false, prices: nil)
      payload = Native.compare_payload(models, :request, request, cache: nil, exact_text: exact_text, output_tokens: output_tokens, sort_by_cost: sort_by_cost, only_fitting: only_fitting, prices: prices)
      Native.read_json(@api, @api[:pool_compare].call(live, payload))
    end
  end
end
