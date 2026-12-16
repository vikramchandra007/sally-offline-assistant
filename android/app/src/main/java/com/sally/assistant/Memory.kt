package com.sally.assistant

import android.content.Context
import org.json.JSONArray
import java.io.File

/**
 * Long-term memory: plain-text facts (plain text hallucinates less than graph memory, per
 * HaluMem), plus the keyword search behind always-on retrieval. Ported from sally_agent.py.
 */
class Memory(ctx: Context) {
    private val file = File(ctx.filesDir, "memory.json")

    @Synchronized
    fun all(): MutableList<String> =
        if (file.exists()) JSONArray(file.readText()).let { a -> MutableList(a.length()) { a.getString(it) } }
        else mutableListOf()

    @Synchronized
    private fun save(facts: List<String>) = file.writeText(JSONArray(facts).toString())

    @Synchronized
    fun remember(fact: String) = save(all() + fact)

    /** Replace the fact that starts with [prefix] (e.g. the user's name) with [fact]. */
    @Synchronized
    fun replace(prefix: String, fact: String) = save(all().filterNot { it.startsWith(prefix) } + fact)

    @Synchronized
    fun forget(query: String): Int {
        val q = words(query)
        val facts = all()
        val kept = facts.filter { (words(it) intersect q).isEmpty() }
        save(kept)
        return facts.size - kept.size
    }

    /** Facts sharing a meaningful word (person/place/thing) with the request; top k. */
    fun search(query: String, k: Int = 3): List<String> {
        val q = words(query) - GENERIC
        return all().map { f -> ((words(f) - GENERIC) intersect q).size to f }
            .filter { it.first > 0 }.sortedByDescending { it.first }.take(k).map { it.second }
    }

    companion object {
        private val STOP = ("the a an my me to of and is are on in at for what whats what's that this it please can you " +
            "with your i i'm im be will from about tell show find").split(" ").toSet()

        // Action words, not WHO/WHAT: matching on them returned "my boss's email" for "email my manager".
        private val GENERIC = ("email emails mail message messages send shoot write note number phone call text address " +
            "contact contacts map meeting moved today tomorrow late").split(" ").toSet()

        /** Meaningful words, possessives removed ("boss's" -> "boss"). */
        fun words(text: String): Set<String> =
            Regex("[a-z0-9']+").findAll(text.lowercase())
                .map { it.value.replace(Regex("'s?$"), "") }
                .filter { it.length > 2 && it !in STOP }.toSet()
    }
}
