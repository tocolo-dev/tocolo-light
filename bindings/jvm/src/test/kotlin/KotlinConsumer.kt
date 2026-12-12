import io.tocolo.Tocolo
import io.tocolo.TocoloException
import java.nio.file.Path

fun main(args: Array<String>) {
    val library = Tocolo.load(Path.of(args.single()))
    System.getenv("TOCOLO_TEST_CACHE")?.takeIf { it.isNotEmpty() }?.let { cache ->
        library.open("nlpai-lab/KURE-Reranker-nano", Path.of(cache), true).use { pair ->
            check(pair.rerankPairJson("서울 맛집", "한강 근처 식당을 알려 드릴게요.").contains("\"tokens\":12"))
        }
    }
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
        check(error is TocoloException)
    }
    check(runCatching { model.tokens("closed") }.exceptionOrNull() is IllegalStateException)
    println("Kotlin consumer passed")
}
