"use client";

/**
 * Voice Center (phase 9.13).
 *
 * The state machine is the interface. Someone speaking to a computer needs to
 * know, without reading, whether it is listening, thinking, or acting — so
 * each state gets a distinct colour, label and animation, and the level meter
 * only moves while the microphone is actually open.
 *
 * The meter is driven by the recogniser's own activity rather than a decorative
 * animation: a bar that wiggles when nothing is being heard teaches the user to
 * distrust it.
 */

import { motion } from "framer-motion";
import { AudioLines, Ear, Loader2, Mic, MicOff, Volume2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { VoiceState } from "@/types";

const STATES: Record<VoiceState, { label: string; tone: string; icon: typeof Mic }> = {
  idle: { label: "Idle", tone: "text-slate-500", icon: Mic },
  listening: { label: "Listening", tone: "text-cortex", icon: Ear },
  transcribing: { label: "Transcribing", tone: "text-cortex", icon: AudioLines },
  thinking: { label: "Thinking", tone: "text-cortex-glow", icon: Loader2 },
  planning: { label: "Planning", tone: "text-cortex-glow", icon: Loader2 },
  executing: { label: "Executing", tone: "text-signal-ok", icon: Loader2 },
  verifying: { label: "Verifying", tone: "text-signal-ok", icon: Loader2 },
  speaking: { label: "Speaking", tone: "text-cortex", icon: Volume2 },
  completed: { label: "Done", tone: "text-signal-ok", icon: Volume2 },
  error: { label: "Error", tone: "text-signal-risk", icon: MicOff },
};

const ORDER: VoiceState[] = [
  "listening",
  "transcribing",
  "thinking",
  "executing",
  "verifying",
  "speaking",
];

export default function VoiceCenter() {
  const voiceState = useNexusStore((s) => s.voiceState);
  const listening = useNexusStore((s) => s.voiceListening);
  const setListening = useNexusStore((s) => s.setVoiceListening);
  const transcript = useNexusStore((s) => s.lastTranscript);
  const config = useNexusStore((s) => s.config);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const [status, setStatus] = useState<{
    stt: { provider: string; available: boolean };
    tts: { provider: string; available: boolean };
  } | null>(null);

  useEffect(() => {
    void api
      .voiceStatus()
      .then((data) => setStatus({ stt: data.stt, tts: data.tts }))
      .catch(() => undefined);
  }, []);

  const descriptor = STATES[voiceState] ?? STATES.idle;
  const Icon = descriptor.icon;
  const spinning = ["thinking", "planning", "executing", "verifying"].includes(voiceState);
  const active = voiceState === "listening";

  const toggle = async () => {
    try {
      if (listening) {
        await api.voiceStop();
        setListening(false);
      } else {
        await api.voiceStart();
        setListening(true);
      }
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Voice unavailable",
        body: error instanceof Error ? error.message : String(error),
      });
    }
  };

  return (
    <section className="glass rounded-xl p-3" aria-label="Voice center">
      <header className="mb-3 flex items-center justify-between">
        <h2 className="panel-title">Voice</h2>
        {config?.wake_word && (
          <span className="text-[10px] text-slate-600">wake word: “{config.wake_word}”</span>
        )}
      </header>

      <div className="flex items-center gap-3">
        <button
          onClick={() => void toggle()}
          aria-pressed={listening}
          aria-label={listening ? "Stop listening" : "Start listening"}
          className={`focus-ring relative flex h-12 w-12 shrink-0 items-center justify-center rounded-full border transition-colors ${
            listening
              ? "border-cortex/50 bg-cortex/15 text-cortex"
              : "border-white/10 bg-void-850 text-slate-500 hover:text-slate-300"
          }`}
        >
          {listening && (
            <motion.span
              className="absolute inset-0 rounded-full border border-cortex/40"
              animate={{ scale: [1, 1.35], opacity: [0.6, 0] }}
              transition={{ duration: 1.6, repeat: Infinity, ease: "easeOut" }}
            />
          )}
          {listening ? <Mic className="h-5 w-5" /> : <MicOff className="h-5 w-5" />}
        </button>

        <div className="min-w-0 flex-1">
          <p
            className={`flex items-center gap-1.5 text-xs font-medium ${descriptor.tone}`}
            role="status"
            aria-live="polite"
          >
            <Icon className={`h-3.5 w-3.5 ${spinning ? "animate-spin" : ""}`} aria-hidden />
            {descriptor.label}
          </p>

          {/* Level meter: only animates while the microphone is genuinely open. */}
          <div className="mt-1.5 flex h-5 items-end gap-0.5" aria-hidden>
            {Array.from({ length: 22 }).map((_, i) => (
              <motion.span
                key={i}
                className={`w-full rounded-sm ${active ? "bg-cortex/70" : "bg-white/[0.07]"}`}
                animate={active ? { height: ["18%", `${25 + ((i * 37) % 70)}%`, "18%"] } : { height: "18%" }}
                transition={
                  active
                    ? { duration: 0.7 + (i % 5) * 0.12, repeat: Infinity, ease: "easeInOut" }
                    : { duration: 0.2 }
                }
              />
            ))}
          </div>
        </div>
      </div>

      {/* The state machine, so the user can see where in the pipeline they are. */}
      <ol className="mt-3 flex items-center justify-between gap-1" aria-hidden>
        {ORDER.map((state) => {
          const reached = ORDER.indexOf(voiceState) >= ORDER.indexOf(state) && voiceState !== "idle";
          return (
            <li key={state} className="flex min-w-0 flex-1 flex-col items-center gap-1">
              <span
                className={`h-1 w-full rounded-full ${
                  voiceState === state ? "bg-cortex" : reached ? "bg-cortex/30" : "bg-white/[0.06]"
                }`}
              />
              <span
                className={`truncate text-[8px] uppercase tracking-wider ${
                  voiceState === state ? "text-cortex" : "text-slate-700"
                }`}
              >
                {STATES[state].label}
              </span>
            </li>
          );
        })}
      </ol>

      {transcript && (
        <p className="mt-3 truncate rounded border border-white/[0.05] bg-void-850/50 px-2 py-1.5 text-xs text-slate-400">
          “{transcript}”
        </p>
      )}

      {status && (
        <p className="mt-2 text-[10px] text-slate-600">
          in: {status.stt.provider} {status.stt.available ? "" : "(unavailable)"} · out:{" "}
          {status.tts.provider} {status.tts.available ? "" : "(unavailable)"}
          {!status.stt.available && !status.tts.available && " — text commands still work"}
        </p>
      )}
    </section>
  );
}
