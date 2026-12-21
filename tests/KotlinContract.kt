import java.io.File
import java.util.HexFormat
import tocolo.light.Estimator

fun main(args: Array<String>) {
    val rows = File(args.single()).readLines()
    check(rows.size >= 64)
    rows.forEach { line ->
        val f = line.split('\t')
        val mode = Estimator.Mode.valueOf(f[1].uppercase())
        val counter = Estimator(f[0], mode)
        val part = HexFormat.of().parseHex(if (f[2] == "-") "" else f[2])
        val text = part.decodeToString().repeat(f[3].toInt())
        val value = counter.estimate(text)
        check(value.mode() == mode && value.family() == f[4])
        check(value.tokens() == f[5].toLong() && value.tokens() == counter.tokens(text))
        check(value.sampledBytes() == f[6].toLong() && value.totalBytes() == f[7].toLong())
        check(value.sampled() == (value.sampledBytes() < value.totalBytes()))
        check(value.quality() == "estimate" && value.method() == "tocolo-light-v1")
    }
    check(runCatching { Estimator("unknown") }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Estimator().tokens("\uD800") }.exceptionOrNull() is IllegalArgumentException)
    val v3 = Estimator.V3("gpt-4o", Estimator.V3Mode.SELECTIVE)
    val full = Estimator.V3("gpt-4o", Estimator.V3Mode.FULL).tokens("hello world from Kotlin!")
    val st = v3.stream()
    val prefixTok = st.push("hello ")
    check(st.push("world from Kotlin!") == full)
    val rst = v3.resume("hello ", prefixTok)
    check(kotlin.math.abs(rst.push("world from Kotlin!") - full) <= 1)
    val frag = v3.prepare("hello ").join(v3.prepare("world from Kotlin!"))
    check(frag.tokens() == full && frag.averagedTokens() >= 2)
    println("Kotlin OK · " + rows.size + " v1 vectors + v3 checks")
}
