# frozen_string_literal: true

require "fiddle"
require "json"

# Offline raw-text token estimates. This adapter accepts UTF-8 or binary strings.
module TocoloLight
  VERSION = "0.1.0"
  MODES = %i[balanced fast full tiny selective].freeze
  V1_MODES = %i[balanced fast full tiny].freeze
  DETAILS = %i[auto low medium high original].freeze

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
    UINT = defined?(Fiddle::TYPE_UINT) ? Fiddle::TYPE_UINT : -Fiddle::TYPE_INT
    ULL = defined?(Fiddle::TYPE_ULONG_LONG) ? Fiddle::TYPE_ULONG_LONG : -Fiddle::TYPE_LONG_LONG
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
    TOKENS_BATCH_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_tokens_batch"], [INT, INT, PTR, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    PREFIX_V3 = begin
      Fiddle::Function.new(
        LIB["tocolo_light_v3_prefix_within_tokens"],
        [INT, PTR, LEN, ULL, PTR],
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
        [INT, PTR, LEN, ULL, PTR],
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
    CHAT_OVERHEAD_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_chat_overhead"], [INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    TOOL_OVERHEAD_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_tool_overhead"], [INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    MEDIA_RESOLVE = begin
      Fiddle::Function.new(LIB["tocolo_light_media_resolve"], [PTR, LEN], INT)
    rescue Fiddle::DLError
      nil
    end
    MEDIA_PROFILE_NAME = begin
      Fiddle::Function.new(LIB["tocolo_light_media_profile_name"], [INT], PTR)
    rescue Fiddle::DLError
      nil
    end
    PREFIX_AT_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_prefix_within_tokens_at"], [INT, PTR, LEN, ULL, INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    PREFIX_AT_VALID_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_prefix_within_tokens_at_valid_utf8"], [INT, PTR, LEN, ULL, INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    OVERLAP_START_VALID_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_overlap_start_valid_utf8"], [INT, PTR, LEN, ULL, INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    TOKENS_RANGE_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_tokens_range"], [INT, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    TOKENS_RANGE_BATCH_V3 = begin
      Fiddle::Function.new(LIB["tocolo_light_v3_tokens_range_batch"], [INT, PTR, PTR, LEN, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    MEDIA_IMAGE = begin
      Fiddle::Function.new(LIB["tocolo_light_media_image"], [INT, UINT, UINT, INT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    MEDIA_AUDIO = begin
      Fiddle::Function.new(LIB["tocolo_light_media_audio"], [INT, ULL, UINT, PTR], INT)
    rescue Fiddle::DLError
      nil
    end
    MEDIA_VIDEO = begin
      Fiddle::Function.new(
        LIB["tocolo_light_media_video"],
        [INT, UINT, UINT, INT, ULL, Fiddle::TYPE_CHAR, PTR],
        INT
      )
    rescue Fiddle::DLError
      nil
    end

    def self.buffer(text)
      raise TypeError, "Expected String" unless text.is_a?(String)
      # String is mutable. Keep an immutable snapshot during the native call.
      String.new(text, encoding: Encoding::BINARY).freeze
    end

    # Snapshot before asking an enumerator for the next value. An IO reader
    # can legally reuse its String, and a full tile of large documents would
    # otherwise need an equally large contiguous allocation.
    def self.each_tile(texts)
      tile = []
      size = 0
      texts.each do |text|
        snap = buffer(text)
        if tile.length == 256 || (!tile.empty? && size + snap.bytesize > 1_048_576)
          yield tile, size
          tile = []
          size = 0
        end
        tile << snap
        size += snap.bytesize
      end
      yield tile, size unless tile.empty?
    end

    # Keep pointer/length tables and text bytes in one aligned native slab until
    # Fiddle returns, guaranteeing alignment and immunity to GC compaction.
    def self.batch(fn, args, tile, size, width)
      n = tile.length
      ptr_bytes = n * Fiddle::SIZEOF_VOIDP
      len_bytes = n * Fiddle::SIZEOF_SIZE_T
      data_off = ptr_bytes + len_bytes
      slab = Fiddle::Pointer.malloc([data_off + size, 1].max, Fiddle::RUBY_FREE)
      off = data_off
      ptrs = tile.map do |value|
        next 0 if value.empty?
        start = off
        slab[off, value.bytesize] = value
        off += value.bytesize
        slab.to_i + start
      end.pack("J*")
      lens = tile.map(&:bytesize).pack("J*")
      slab[0, ptr_bytes] = ptrs
      slab[ptr_bytes, len_bytes] = lens
      output = Fiddle::Pointer.malloc(n * width, Fiddle::RUBY_FREE)
      status = fn.call(*args, slab, slab + ptr_bytes, n, output)
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      output[0, n * width].unpack("Q*")
    ensure
      slab.call_free if slab.respond_to?(:call_free)
      output.call_free if output.respond_to?(:call_free)
    end
  end
  private_constant :Native

  BOUNDARIES = %i[char word line paragraph].freeze
  TokenRange = Struct.new(:low, :median, :high, keyword_init: true)

  def self.tokens_range(text, mode: :selective)
    raise LoadError, "Loaded library was built without tokens_range support" unless Native::TOKENS_RANGE_V3
    idx = MODES.index(mode)
    raise ArgumentError, "Invalid Tocolo Light mode" unless idx
    bytes = Native.buffer(text)
    out = Fiddle::Pointer.malloc(24, Fiddle::RUBY_FREE)
    status = Native::TOKENS_RANGE_V3.call(idx, bytes, bytes.bytesize, out)
    raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
    lo, med, hi = out[0, 24].unpack("Q3")
    TokenRange.new(low: lo, median: med, high: hi).freeze
  end

  def self.tokens_range_batch(texts, mode: :selective)
    raise LoadError, "Loaded library was built without tokens_range support" unless Native::TOKENS_RANGE_V3
    m_idx = MODES.index(mode)
    raise ArgumentError, "Invalid Tocolo Light mode" unless m_idx
    out = []
    Native.each_tile(texts) do |tile, size|
      if tile.length == 1 || !Native::TOKENS_RANGE_BATCH_V3
        tile.each { |t| out << tokens_range(t, mode: mode) }
        next
      end
      vals = Native.batch(Native::TOKENS_RANGE_BATCH_V3, [m_idx], tile, size, 24)
      vals.each_slice(3) do |lo, med, hi|
        out << TokenRange.new(low: lo, median: med, high: hi).freeze
      end
    end
    out
  end

  Estimate = Struct.new(:tokens, :sampled_bytes, :total_bytes, :family, :mode, keyword_init: true) do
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

  class Estimator
    attr_reader :family, :mode

    def initialize(model = "universal", mode: :selective, strict: true)
      raise LoadError, "Loaded library was built without v3 support" unless Native::COUNT_V3
      raise TypeError, "strict must be true or false" unless true.equal?(strict) || false.equal?(strict)
      @mode = mode
      @index = MODES.index(mode)
      raise ArgumentError, "Invalid Tocolo Light mode" unless @index
      bytes = Native.buffer(model)
      resolver = strict ? Native::RESOLVE_V3 : Native::RESOLVE_LOOSE_V3
      raise LoadError, "Loaded library was built without loose resolution" unless resolver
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
      Estimate.new(tokens: tokens, sampled_bytes: sampled, total_bytes: bytes.bytesize,
                   family: @family, mode: @mode).freeze
    end

    def tokens(text)
      estimate(text).tokens
    end

    def fits?(text, max_tokens)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      tokens(text) <= max_tokens
    end

    def each_count_tile(texts)
      Native.each_tile(texts) do |tile, size|
        if tile.length == 1 || !Native::TOKENS_BATCH_V3
          yield tile.map { |t| tokens(t) }
        else
          yield Native.batch(Native::TOKENS_BATCH_V3, [@id, @index], tile, size, 8)
        end
      end
    end
    private :each_count_tile

    def tokens_batch(texts)
      out = []
      each_count_tile(texts) { |counts| out.concat(counts) }
      out
    end

    def sum_fields(&block)
      total = 0
      each_count_tile(Enumerator.new(&block)) { |counts| total += counts.sum }
      total
    end
    private :sum_fields

    def prefix_within_tokens(text, max_tokens, boundary: :char)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      b_idx = BOUNDARIES.index(boundary)
      raise ArgumentError, "Invalid split boundary" unless b_idx
      capped_max = [max_tokens, 0xffff_ffff_ffff_ffff].min
      bytes = Native.buffer(text)
      output = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = if Native::PREFIX_AT_V3
                 Native::PREFIX_AT_V3.call(@id, bytes, bytes.bytesize, capped_max, b_idx, output)
               else
                 Native::PREFIX_V3.call(@id, bytes, bytes.bytesize, capped_max, output)
               end
      raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
      output[0, 8].unpack1("Q")
    end

    def truncate(text, max_tokens, boundary: :char)
      bytes = Native.buffer(text)
      cut = prefix_within_tokens(bytes, max_tokens, boundary: boundary)
      bytes.byteslice(0, cut).force_encoding(Encoding::UTF_8)
    end

    def chunks(text, max_tokens, overlap_tokens: 0, boundary: :char)
      raise TypeError, "Expected String" unless text.is_a?(String)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      raise ArgumentError, "overlap_tokens must be non-negative" unless overlap_tokens.is_a?(Integer) && overlap_tokens >= 0
      b_idx = BOUNDARIES.index(boundary)
      raise ArgumentError, "Invalid split boundary" unless b_idx
      bytes = String.new(text, encoding: Encoding::UTF_8).freeze
      raise ArgumentError, "Invalid UTF-8 text" unless bytes.valid_encoding?
      return [] if max_tokens.zero? || bytes.empty?
      max_tokens = [max_tokens, 0xffff_ffff_ffff_ffff].min
      overlap_tokens = [overlap_tokens, 0xffff_ffff_ffff_ffff].min
      eff_overlap = [overlap_tokens, max_tokens - 1].min
      total = bytes.bytesize
      out = []
      pos = 0
      if Native::PREFIX_AT_VALID_V3
        slab = Fiddle::Pointer.malloc([total, 1].max, Fiddle::RUBY_FREE)
        output = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
        begin
          slab[0, total] = bytes
          while pos < total
            rem_len = total - pos
            ptr = slab + pos
            status = Native::PREFIX_AT_VALID_V3.call(@id, ptr, rem_len, max_tokens, b_idx, output)
            raise ArgumentError, "Invalid UTF-8 text" unless status.zero?
            cut = output[0, 8].unpack1("Q")
            if cut.zero?
              lead = bytes.getbyte(pos)
              w = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4))
              cut = [w, rem_len].min
            end
            out << bytes.byteslice(pos, cut)
            break if pos + cut >= total
            step = cut
            if eff_overlap.positive?
              st2 = if Native::OVERLAP_START_VALID_V3
                      Native::OVERLAP_START_VALID_V3.call(@id, ptr, cut, eff_overlap, b_idx, output)
                    else
                      Native::PREFIX_AT_VALID_V3.call(@id, ptr, cut, max_tokens - eff_overlap, b_idx, output)
                    end
              raise ArgumentError, "Invalid UTF-8 text" unless st2.zero?
              step = output[0, 8].unpack1("Q")
              if step.zero?
                lead = bytes.getbyte(pos)
                w = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4))
                step = [w, cut].min
              end
              step = cut if step > cut
            end
            pos += step
          end
          return out
        ensure
          slab.call_free if slab.respond_to?(:call_free)
          output.call_free if output.respond_to?(:call_free)
        end
      end

      bin = Native.buffer(text)
      char_len = lambda do |buf|
        lead = buf.getbyte(0)
        w = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4))
        [w, buf.bytesize].min
      end
      while pos < bin.bytesize
        rem = bin.byteslice(pos, bin.bytesize - pos)
        cut = prefix_within_tokens(rem, max_tokens, boundary: boundary)
        cut = char_len.call(rem) if cut.zero?
        piece_bytes = rem.byteslice(0, cut)
        out << piece_bytes.force_encoding(Encoding::UTF_8)
        break if pos + cut >= bin.bytesize
        step = cut
        if eff_overlap.positive?
          step = prefix_within_tokens(piece_bytes, max_tokens - eff_overlap, boundary: boundary)
          step = char_len.call(piece_bytes) if step.zero?
          step = cut if step > cut
        end
        pos += step
      end
      out
    end

    def stream
      Stream.from_id(@id, @family)
    end

    def resume(prefix, known_tokens)
      Stream.resume_id(@id, @family, prefix, known_tokens)
    end

    def prepare(text)
      Fragment.prepare_id(@id, @family, text)
    end

    def chat_overhead
      raise LoadError, "Loaded library was built without chat support" unless Native::CHAT_OVERHEAD_V3
      output = Fiddle::Pointer.malloc(12, Fiddle::RUBY_FREE)
      status = Native::CHAT_OVERHEAD_V3.call(@id, output)
      raise RuntimeError, "Invalid estimator profile" unless status.zero?
      output[0, 12].unpack("L3")
    end

    TEXT_BLOCK_TYPES = %w[text input_text output_text].freeze

    def push_content_parts(content, parts)
      return if content.nil?
      if content.is_a?(String)
        parts << content
        return
      end
      raise TypeError, "Expected String, Array, or nil for message content" unless content.is_a?(Array)
      content.each do |block|
        raise TypeError, "Expected Hash for content block" unless block.is_a?(Hash)
        kind = block.key?(:type) ? block[:type] : block["type"]
        next if !kind.nil? && !((kind.is_a?(String) || kind.is_a?(Symbol)) && TEXT_BLOCK_TYPES.include?(kind.to_s))
        txt = block.key?(:text) ? block[:text] : block["text"]
        next if txt.nil?
        raise TypeError, "Expected String text in content block" unless txt.is_a?(String)
        parts << txt
      end
    end
    private :push_content_parts

    def role_cost(role, cache)
      # Limit the per-request cache and always score custom String subclasses
      # by their bytes, independent of any overridden hash or equality methods.
      return tokens(role) unless role.instance_of?(String) && role.bytesize <= 32
      cache.fetch(role) do
        cost = tokens(role)
        cache[role] = cost if cache.size < 32
        cost
      end
    end
    private :role_cost

    def chat_tokens(messages)
      per_msg, per_name, primer = chat_overhead
      role_cache = {}
      framing = 0
      count = 0
      fields = sum_fields do |parts|
        messages.each do |msg|
          raise TypeError, "Expected Hash for message" unless msg.is_a?(Hash)
          role = msg.key?(:role) ? msg[:role] : msg["role"]
          role = "" if role.nil?
          role = role.to_s if role.is_a?(Symbol)
          raise TypeError, "Expected String or Symbol for message role" unless role.is_a?(String)
          content = msg.key?(:content) ? msg[:content] : msg["content"]
          name = msg.key?(:name) ? msg[:name] : msg["name"]
          count += 1
          framing += per_msg + role_cost(role, role_cache)
          push_content_parts(content, parts)
          unless name.nil?
            framing += per_name
            parts << name
          end
        end
      end
      count.zero? ? 0 : primer + framing + fields
    end

    def tool_overhead
      raise LoadError, "Loaded library was built without tool overhead support" unless Native::TOOL_OVERHEAD_V3
      output = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::TOOL_OVERHEAD_V3.call(@id, output)
      raise RuntimeError, "Invalid estimator profile" unless status.zero?
      output[0, 8].unpack("L2")
    end

    def tools_tokens(tools)
      base, per_tool = tool_overhead
      count = 0
      fields = sum_fields do |parts|
        tools.each do |tool|
          raise TypeError, "Expected Hash for tool" unless tool.is_a?(Hash)
          fn = tool.key?(:function) ? tool[:function] : tool["function"]
          src = fn.is_a?(Hash) ? fn : tool
          name = src.key?(:name) ? src[:name] : src["name"]
          desc = src.key?(:description) ? src[:description] : src["description"]
          name = "" if name.nil?
          desc = "" if desc.nil?
          name = name.to_s if name.is_a?(Symbol)
          desc = desc.to_s if desc.is_a?(Symbol)
          raise TypeError, "Expected String or Symbol for tool name" unless name.is_a?(String)
          raise TypeError, "Expected String or Symbol for tool description" unless desc.is_a?(String)
          params = src.key?(:parameters_json) ? src[:parameters_json] : src["parameters_json"]
          params = src.key?(:parameters) ? src[:parameters] : src["parameters"] if params.nil?
          params = src.key?(:input_schema) ? src[:input_schema] : src["input_schema"] if params.nil?
          params = "" if params.nil?
          params_str = params.is_a?(String) ? params : JSON.dump(params)
          count += 1
          parts << name << desc << params_str
        end
      end
      count.zero? ? 0 : base + count * per_tool + fields
    end

    def snapshot_message(msg)
      return msg unless msg.is_a?(Hash)
      saved = {}
      %i[role content name].each do |key|
        value = msg.key?(key) ? msg[key] : msg[key.to_s]
        saved[key] = if key == :content && value.is_a?(Array)
                       value.map do |part|
                         next part unless part.is_a?(Hash)
                         part.transform_values { |v| v.is_a?(String) ? v.dup : v }
                       end
                     else
                       value.is_a?(String) ? value.dup : value
                     end
      end
      saved
    end
    private :snapshot_message

    def fit_messages(messages, max_tokens, keep_leading: 1)
      raise ArgumentError, "max_tokens must be non-negative" unless max_tokens.is_a?(Integer) && max_tokens >= 0
      raise ArgumentError, "keep_leading must be non-negative" unless keep_leading.is_a?(Integer) && keep_leading >= 0
      # The reverse pass needs an independent value for each yielded message.
      list = messages.is_a?(Array) ? messages : messages.map { |m| snapshot_message(m) }
      n = list.length
      if n.zero?
        return {
          kept_leading: 0, drop_start: 0, drop_end: 0,
          dropped_count: 0, kept_count: 0, total_tokens: 0
        }
      end
      per_msg, per_name, primer = chat_overhead
      role_cache = {}
      msg_cost = lambda do |msg|
        raise TypeError, "Expected Hash for message" unless msg.is_a?(Hash)
        role = msg.key?(:role) ? msg[:role] : msg["role"]
        role = "" if role.nil?
        role = role.to_s if role.is_a?(Symbol)
        raise TypeError, "Expected String or Symbol for message role" unless role.is_a?(String)
        content = msg.key?(:content) ? msg[:content] : msg["content"]
        name = msg.key?(:name) ? msg[:name] : msg["name"]
        c = per_msg + role_cost(role, role_cache)
        if content.is_a?(String)
          c += tokens(content)
        elsif !content.nil?
          c += sum_fields { |parts| push_content_parts(content, parts) }
        end
        c += per_name + tokens(name) unless name.nil?
        c
      end
      pinned = [keep_leading, n].min
      total = 0
      kept_leading = 0
      pinned.times do |i|
        cost = msg_cost.call(list[i])
        nxt = (kept_leading.zero? ? primer : total) + cost
        break if nxt > max_tokens
        total = nxt
        kept_leading += 1
      end
      drop_end = n
      if kept_leading == pinned
        idx = n - 1
        while idx >= pinned
          cost = msg_cost.call(list[idx])
          nxt = (total.zero? ? primer : total) + cost
          break if nxt > max_tokens
          total = nxt
          drop_end = idx
          idx -= 1
        end
      end
      drop_start = kept_leading
      dropped = drop_end - drop_start
      {
        kept_leading: kept_leading,
        drop_start: drop_start,
        drop_end: drop_end,
        dropped_count: dropped,
        kept_count: n - dropped,
        total_tokens: total
      }
    end
  end

  class Stream
    attr_reader :family

    def self.from_id(id, family)
      raise LoadError, "Loaded library was built without stream support" unless Native::STREAM_INIT_V3
      buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      status = Native::STREAM_INIT_V3.call(id, buf)
      raise ArgumentError, "Unknown Tocolo Light model or family" unless status.zero?
      obj = allocate
      obj.instance_variable_set(:@lock, Mutex.new)
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@family, family)
      obj
    end

    def self.resume_id(id, family, prefix, known_tokens)
      raise LoadError, "Loaded library was built without resume support" unless Native::STREAM_RESUME_V3
      raise ArgumentError, "known_tokens must be non-negative" unless known_tokens.is_a?(Integer) && known_tokens >= 0
      raise ArgumentError, "Invalid prefix token count" if known_tokens > 0xffff_ffff_ffff_ffff
      bytes = Native.buffer(prefix)
      buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      status = Native::STREAM_RESUME_V3.call(id, bytes, bytes.bytesize, known_tokens, buf)
      raise ArgumentError, "Invalid UTF-8 prefix" if status == -2
      raise ArgumentError, "Invalid prefix token count" unless status.zero?
      obj = allocate
      obj.instance_variable_set(:@lock, Mutex.new)
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@family, family)
      obj
    end

    def self.resume(prefix, known_tokens, model = "universal", strict: true)
      est = Estimator.new(model, mode: :full, strict: strict)
      resume_id(est.instance_variable_get(:@id), est.family, prefix, known_tokens)
    end

    def initialize(model = "universal", strict: true)
      est = Estimator.new(model, mode: :full, strict: strict)
      s = est.stream
      @lock = Mutex.new
      @buf = s.instance_variable_get(:@buf)
      @family = s.family
    end

    # Fiddle can release the VM lock during native calls. Ruby dup and clone
    # must take the same independent checkpoint as the explicit copy method.
    def initialize_copy(source)
      super
      @lock = Mutex.new
      @buf = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      source.instance_variable_get(:@lock).synchronize do
        @buf[0, 40] = source.instance_variable_get(:@buf)[0, 40]
      end
    end

    def copy
      dup
    end

    def push(chunk)
      bytes = Native.buffer(chunk)
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = @lock.synchronize { Native::STREAM_PUSH_V3.call(@buf, bytes, bytes.bytesize, out) }
      raise ArgumentError, "Invalid UTF-8 chunk" if status == -2
      raise RangeError, "Stream overflow or invalid state" unless status.zero?
      out[0, 8].unpack1("Q")
    end

    def tokens
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = @lock.synchronize { Native::STREAM_TOKENS_V3.call(@buf, out) }
      raise RuntimeError, "Corrupt stream state" unless status.zero?
      out[0, 8].unpack1("Q")
    end
  end

  class Fragment
    attr_reader :family

    def self.prepare_id(id, family, text)
      raise LoadError, "Loaded library was built without fragment support" unless Native::FRAG_PREPARE_V3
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
      est = Estimator.new(model, mode: :full, strict: strict)
      f = est.prepare(text)
      @buf = f.instance_variable_get(:@buf)
      @id = f.instance_variable_get(:@id)
      @family = f.family
      freeze
    end

    def join(other)
      raise TypeError, "Expected Fragment" unless other.is_a?(Fragment)
      buf = Fiddle::Pointer.malloc(64, Fiddle::RUBY_FREE)
      status = Native::FRAG_JOIN_V3.call(@buf, other.instance_variable_get(:@buf), buf)
      raise ArgumentError, "Cannot join Fragments from different families" if status == -1
      raise RangeError, "Fragment length overflow or invalid state" unless status.zero?
      obj = self.class.allocate
      obj.instance_variable_set(:@buf, buf)
      obj.instance_variable_set(:@id, @id)
      obj.instance_variable_set(:@family, @family)
      obj.freeze
    end

    def splice(insert, suffix)
      raise TypeError, "Expected Fragment" unless suffix.is_a?(Fragment)
      raise ArgumentError, "Cannot join Fragments from different families" if @id != suffix.instance_variable_get(:@id)
      mid = self.class.prepare_id(@id, @family, insert)
      join(mid).join(suffix).tokens
    end

    def tokens
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::FRAG_TOKENS_V3.call(@buf, out)
      raise RuntimeError, "Corrupt fragment state" unless status.zero?
      out[0, 8].unpack1("Q")
    end

    def averaged_tokens
      raise LoadError, "Loaded library was built without averaged_tokens support" unless Native::FRAG_AVERAGED_TOKENS_V3
      out = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      status = Native::FRAG_AVERAGED_TOKENS_V3.call(@buf, out)
      raise RuntimeError, "Corrupt fragment state" unless status.zero?
      out[0, 8].unpack1("Q")
    end
  end

  V1Estimate = Struct.new(:tokens, :sampled_bytes, :total_bytes, :family, :mode, keyword_init: true) do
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

  class V1Estimator
    attr_reader :family, :mode

    def initialize(model = "o200k", mode: :balanced)
      @mode = mode
      @index = V1_MODES.index(mode)
      raise ArgumentError, "Invalid Tocolo Light v1 mode" unless @index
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
      V1Estimate.new(tokens: tokens, sampled_bytes: sampled, total_bytes: bytes.bytesize,
                     family: @family, mode: @mode).freeze
    end

    def tokens(text)
      estimate(text).tokens
    end
  end

  MediaCounts = Struct.new(:image, :audio, :video, :clipped_audio, keyword_init: true) do
    def total
      image + audio + video
    end

    def method
      "tocolo-light-media-v1"
    end
  end

  class MediaEstimator
    attr_reader :profile

    def initialize(model)
      raise LoadError, "Loaded library was built without media support" unless Native::MEDIA_RESOLVE
      bytes = Native.buffer(model)
      @id = Native::MEDIA_RESOLVE.call(bytes, bytes.bytesize)
      raise ArgumentError, "Unsupported media model" if @id.negative?
      @profile = Native::MEDIA_PROFILE_NAME.call(@id).to_s.freeze
      freeze
    end

    def image(width, height, detail: :auto)
      d = DETAILS.index(detail)
      raise ArgumentError, "Invalid detail mode" unless d
      validate_u32(width, "width")
      validate_u32(height, "height")
      output = Fiddle::Pointer.malloc(32, Fiddle::RUBY_FREE)
      status = Native::MEDIA_IMAGE.call(@id, width, height, d, output)
      unpack_counts(status, output)
    end

    def audio(frames, rate)
      validate_u64(frames, "frames")
      validate_u32(rate, "rate")
      output = Fiddle::Pointer.malloc(32, Fiddle::RUBY_FREE)
      status = Native::MEDIA_AUDIO.call(@id, frames, rate, output)
      unpack_counts(status, output)
    end

    def video(width, height, millis, detail: :auto, soundtrack: false)
      raise TypeError, "soundtrack must be true or false" unless true.equal?(soundtrack) || false.equal?(soundtrack)
      d = DETAILS.index(detail)
      raise ArgumentError, "Invalid detail mode" unless d
      validate_u32(width, "width")
      validate_u32(height, "height")
      validate_u64(millis, "millis")
      output = Fiddle::Pointer.malloc(32, Fiddle::RUBY_FREE)
      status = Native::MEDIA_VIDEO.call(@id, width, height, d, millis, soundtrack ? 1 : 0, output)
      unpack_counts(status, output)
    end

    private

    def validate_u32(val, name)
      raise ArgumentError, "#{name} must be a non-negative 32-bit integer" unless val.is_a?(Integer) && val >= 0 && val <= 0xffff_ffff
    end

    def validate_u64(val, name)
      raise ArgumentError, "#{name} must be a non-negative 64-bit integer" unless val.is_a?(Integer) && val >= 0 && val <= 0xffff_ffff_ffff_ffff
    end

    def unpack_counts(status, output)
      raise RangeError, "Media token count overflow" if status == -7
      raise ArgumentError, "Unsupported or invalid media request" unless status.zero?
      img, aud, vid, clipped = output[0, 25].unpack("Q3C")
      MediaCounts.new(image: img, audio: aud, video: vid, clipped_audio: clipped != 0).freeze
    end
  end
end
