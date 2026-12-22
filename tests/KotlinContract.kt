import java.io.File
import java.util.HexFormat
import tocolo.light.Estimator

fun main(args: Array<String>) {
    val rows = File(args.single()).readLines()
    check(rows.size >= 64)
    rows.forEach { line ->
        val f = line.split('\t')
        val mode = Estimator.V1Mode.valueOf(f[1].uppercase())
        val counter = Estimator.V1(f[0], mode)
        val part = HexFormat.of().parseHex(if (f[2] == "-") "" else f[2])
        val text = part.decodeToString().repeat(f[3].toInt())
        val value = counter.estimate(text)
        check(value.mode() == mode && value.family() == f[4])
        check(value.tokens() == f[5].toLong() && value.tokens() == counter.tokens(text))
        check(value.sampledBytes() == f[6].toLong() && value.totalBytes() == f[7].toLong())
        check(value.sampled() == (value.sampledBytes() < value.totalBytes()))
        check(value.quality() == "estimate" && value.method() == "tocolo-light-v1")
    }
    check(runCatching { Estimator.V1("unknown") }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Estimator.V1().tokens("\uD800") }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Estimator("unknown") }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Estimator().tokens("\uD800") }.exceptionOrNull() is IllegalArgumentException)
    val est = Estimator("gpt-4o", Estimator.Mode.SELECTIVE)
    val full = Estimator("gpt-4o", Estimator.Mode.FULL).tokens("hello world from Kotlin!")
    val st = est.stream()
    val prefixTok = st.push("hello ")
    check(st.push("world from Kotlin!") == full)
    val rst = est.resume("hello ", prefixTok)
    check(kotlin.math.abs(rst.push("world from Kotlin!") - full) <= 1)
    val frag = est.prepare("hello ").join(est.prepare("world from Kotlin!"))
    check(frag.tokens() == full && frag.averagedTokens() >= 2)
    check(est.chatTokens(listOf(Estimator.Message("user", "hello world"))) > 5)
    check(Estimator.Media("gpt-6-astra").image(2048, 2048, Estimator.Detail.HIGH).total() == 3000L)
    val rb = Estimator.tokensRangeBatch(listOf("hello world", "中文🚀", ""))
    check(rb.size == 3 && rb[0] == Estimator.tokensRange("hello world") && rb[2].high() == 0L)
    println("Kotlin OK · " + rows.size + " v1 vectors + unified/chat/media checks")
}
