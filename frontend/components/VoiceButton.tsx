"use client";

import { motion } from "framer-motion";
import { Mic, MicOff } from "lucide-react";
import { useEffect } from "react";
import { api } from "@/lib/api";
import { useSpeechRecognition } from "@/hooks/useSpeechRecognition";
import { useNexusStore } from "@/stores/useNexusStore";

export default function VoiceButton() {
  const notify = useNexusStore((s) => s.pushNotification);
  const setListening = useNexusStore((s) => s.setVoiceListening);
  const voiceState = useNexusStore((s) => s.voiceState);
  const config = useNexusStore((s) => s.config);

  const { supported, listening, interim, error, toggle, stop } = useSpeechRecognition(
    (text) => {
      void api.submitTranscript(text, true).catch((exc) =>
        notify({ tone: "error", title: "Voice command failed", body: String(exc) }),
      );
    },
  );

  useEffect(() => setListening(listening), [listening, setListening]);

  useEffect(() => {
    if (error) notify({ tone: "warn", title: "Microphone", body: error });
  }, [error, notify]);

  // Stop capturing while Nexus is talking, so it does not hear itself.
  useEffect(() => {
    if (voiceState === "speaking" && listening) stop();
  }, [voiceState, listening, stop]);

  const wake = config?.wake_word ?? "nexus";

  return (
    <div className="relative">
      <motion.button
        type="button"
        onClick={toggle}
        disabled={!supported}
        whileTap={{ scale: 0.94 }}
        title={
          supported
            ? listening
              ? "Stop listening"
              : `Speak a command (say "${wake}, …" or just the command)`
            : "Speech recognition needs Chrome or Edge"
        }
        className={`focus-ring relative flex h-11 w-11 items-center justify-center rounded-xl border transition-colors ${
          listening
            ? "border-signal-risk/50 bg-signal-risk/15 text-signal-risk"
            : supported
              ? "border-white/10 bg-void-800 text-slate-400 hover:text-cortex"
              : "cursor-not-allowed border-white/5 bg-void-850 text-slate-700"
        }`}
      >
        {listening && (
          <span className="absolute inset-0 animate-pulse-ring rounded-xl border border-signal-risk/40" />
        )}
        {supported ? <Mic className="h-4 w-4" /> : <MicOff className="h-4 w-4" />}
      </motion.button>

      {interim && (
        <div className="absolute bottom-full left-1/2 mb-2 w-max max-w-xs -translate-x-1/2 rounded-lg border border-white/10 bg-void-850 px-3 py-1.5 text-xs text-slate-300 shadow-glass">
          {interim}
        </div>
      )}
    </div>
  );
}
