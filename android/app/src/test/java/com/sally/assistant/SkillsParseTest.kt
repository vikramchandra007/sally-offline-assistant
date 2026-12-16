package com.sally.assistant

import android.content.ContextWrapper
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Runs many phrasings through the skill matcher on the PC (no phone needed).
 * Expected = the banner Sally would show, or null = "not a skill, let the brain decide".
 * Speech-to-text gives lowercase words with numbers spelled out, so both styles are tested.
 */
class SkillsParseTest {
    private val ctx = ContextWrapper(null)
    private val overlay = Overlay(ctx) {}
    private val skills = Skills(ctx, Memory(ctx), overlay, ScreenEyes(ctx, overlay), ConversationLog(ctx))

    private val cases = listOf(
        // Quick Settings switches
        "Turn on Bluetooth." to "Turning on Bluetooth…",
        "turn bluetooth off please" to "Turning off Bluetooth…",
        "Hey Sally, can you switch off the wifi" to "Turning off Wi-Fi…",
        "is wi-fi on" to "Checking Wi-Fi…",
        "Enable airplane mode" to "Turning on Airplane mode…",
        "turn on wifi hotspot" to "Turning on Mobile Hotspot…",
        "turn off mobile data" to "Turning off Mobile data…",
        "turn on data saver" to null,
        "turn on battery saver" to "Turning on Power saving…",
        "turn on do not disturb" to "Turning on Do not disturb…",
        "Turn on dark mode." to "Turning on Dark mode…",
        "turn on location" to "Turning on Location…",
        "show my location on the map" to null,
        "Turn on the flashlight." to "Turning on the flashlight…",
        "turn off the torch" to "Turning off the flashlight…",
        // the clock, past chats, the user's name
        "what time is it" to "Checking the clock…",
        "what's the date today" to "Checking the date…",
        "what day is it" to "Checking the date…",
        "what did we talk about yesterday" to "Looking back at our chats…",
        "summarize our past chat" to "Looking back at our chats…",
        "what did I ask you earlier" to "Looking back at our chats…",
        "my name is Rohan" to "Remembering your name…",
        "what's my name" to "Checking my memory…",
        "My name is ..., I'm not telling you" to null,
        // alarms and timers
        "Set an alarm for 6:30 tomorrow morning." to "Setting an alarm for 6:30 AM…",
        "set an alarm for six thirty tomorrow morning" to "Setting an alarm for 6:30 AM…",
        "wake me up at seven a m" to "Setting an alarm for 7:00 AM…",
        "set an alarm for 7 pm" to "Setting an alarm for 7:00 PM…",
        "alarm at ten tonight" to "Setting an alarm for 10:00 PM…",
        "set an alarm for half past six" to "Setting an alarm for 6:30 AM…",
        "set an alarm for six oh five" to "Setting an alarm for 6:05 AM…",
        "set an alarm for noon" to "Setting an alarm for 12:00 PM…",
        "cancel my alarm" to "Opening your alarms…",
        "Set a timer for 10 minutes." to "Starting a 10 minutes timer…",
        "set a timer for ten minutes" to "Starting a 10 minutes timer…",
        "set a timer for one hour" to "Starting a 1 hour timer…",
        "timer for half an hour" to "Starting a 30 minutes timer…",
        "set a timer for ninety seconds" to "Starting a 90 seconds timer…",
        // volume and media
        "Turn the volume up." to "Changing the volume…",
        "make it louder" to "Changing the volume…",
        "set the volume to fifty percent" to "Setting the volume…",
        "mute" to "Changing the volume…",
        "pause the music" to "Controlling playback…",
        "next song" to "Controlling playback…",
        // screen commands
        "go back" to "Going back…",
        "Go home." to "Going home…",
        "scroll down" to "Scrolling down…",
        "tap connections" to "Looking for \"connections\"…",
        "press the save button" to "Looking for \"save\"…",
        "type hello world" to "Typing…",
        "show my notifications" to "Opening notifications…",
        "lock the screen" to "Locking the screen…",
        // other skills
        "take a screenshot" to "Taking a screenshot…",
        "what's my battery level" to "Checking the battery…",
        "take a selfie" to "Opening the camera…",
        "play lofi beats on youtube" to "Finding it on YouTube…",
        "search the web for pizza near me" to "Searching the web…",
        "call 555 0134" to "Getting the number…",
        "text mom saying I'm running late" to "Writing the message…",
        "open bluetooth settings" to "Opening Bluetooth settings…",
        // more freedom
        "what's on my screen" to "Reading the screen…",
        "read this to me" to "Reading the screen…",
        "swipe left" to "Swiping left…",
        "swipe up" to "Swiping up…",
        "put my phone on vibrate" to "Changing the sound mode…",
        "turn on silent mode" to "Changing the sound mode…",
        "turn the brightness up" to "Changing the brightness…",
        "set brightness to seventy percent" to "Changing the brightness…",
        "make the screen brighter" to "Changing the brightness…",
        "open display settings" to "Opening Display settings…",
        "open wikipedia.org" to "Opening wikipedia.org…",
        "navigate to phoenix mall" to "Getting directions…",
        "take me to the airport" to "Getting directions…",
        "take a photo" to "Opening the camera…",
        // finding things on screen
        "show numbers" to "Numbering the screen…",
        "show the labels on the screen" to "Numbering the screen…",
        "where is the settings icon" to "Looking for \"settings\"…",
        "where's wi-fi" to "Looking for \"wi-fi\"…",
        "long press the gallery icon" to "Looking for \"gallery\"…",
        "drag gallery to camera" to "Dragging…",
        "drag 3 to 7" to "Dragging…",
        "drag down" to "Swiping down…",
        "pull down from the top" to "Pulling down from the top…",
        "click on the camera icon" to "Looking for \"camera\"…",
        "show pointer" to "Showing the pointer…",
        "skip the ad" to "Skipping the ad…",
        "what's playing" to "Checking what's playing…",
        "Can you hear me Sally" to "Listening…",
        "Hey Sally, I want you to turn on Bluetooth" to "Turning on Bluetooth…",
        "oen bluetooth settings" to "Opening Bluetooth settings…",
        "what song is this" to "Checking what's playing…",
        "show the grid" to "Showing the pointer…",
        "mouse mode" to "Showing the pointer…",
        // the brain's job, not a skill
        "Show me the Gateway of India on the map." to null,
        "Email my boss that I'll be late today." to null,
        "Remember that my boss's email is raj@corp.com." to null,
        "What's your name?" to null,
        "Create an event called Gym tomorrow at 6 PM." to null,
        "call me Sally" to "Remembering your name…",   // "call me X" = what to call the user, not a phone call
    )

    @Test
    fun phrasings() {
        val wrong = cases.mapNotNull { (said, want) ->
            val got = skills.match(said)?.banner
            if (got == want) null else "  \"$said\"\n      expected: $want\n      got:      $got"
        }
        println("${cases.size - wrong.size}/${cases.size} phrasings understood correctly")
        assertEquals("Misunderstood:\n" + wrong.joinToString("\n"), 0, wrong.size)
    }
}
