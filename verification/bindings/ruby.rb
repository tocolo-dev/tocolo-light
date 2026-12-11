require "json"
require "lexcount"

begin
  Lexcount::Counter.open(ARGV[0], cache: ARGV[1]) do |counter|
    puts JSON.generate(counter.count(JSON.parse(ARGV[2])))
  end
rescue Lexcount::Error => error
  warn error.message
  exit 42
end
