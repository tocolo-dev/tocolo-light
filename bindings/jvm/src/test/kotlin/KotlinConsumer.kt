import io.lexcount.Lexcount
import io.lexcount.LexcountException
import java.nio.file.Path

fun main(args: Array<String>) {
    val library = Lexcount.load(Path.of(args.single()))
    val model = library.open("gpt-4o", true)
    model.use { counter ->
        check(counter.tokens("hello world") == 2L)
        val batch: LongArray = counter.textBatch(listOf("a\u0000b", "東京", ""))
        check(batch.contentEquals(longArrayOf(3, 1, 0)))
        check(counter.textJson("🧪") == counter.countJson("""{"op":"text","text":"🧪"}"""))
        for (edit in listOf("hi", "hi\u0000👋", "文", "")) {
            check(counter.recountJson(edit) == counter.textJson(edit))
        }
        val error = runCatching { counter.countJson("""{"op":"unknown"}""") }.exceptionOrNull()
        check(error is LexcountException)
    }
    check(runCatching { model.tokens("closed") }.exceptionOrNull() is IllegalStateException)
    println("Kotlin consumer passed")
}
