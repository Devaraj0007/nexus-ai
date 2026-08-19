"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Wraps the browser's Web Speech API.
 *
 * This is the default speech-to-text path: recognition happens on the client,
 * and only the recognised text is sent to the backend. Chrome and Edge support
 * it natively; elsewhere `supported` is false and the UI falls back to typing.
 */

type SpeechRecognitionLike = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onresult: ((event: any) => void) | null;
  onerror: ((event: any) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
};

function getRecogniser(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as Record<string, unknown>;
  return (w.SpeechRecognition ?? w.webkitSpeechRecognition) as
    | (new () => SpeechRecognitionLike)
    | null;
}

export function useSpeechRecognition(onFinal: (text: string) => void) {
  const [supported, setSupported] = useState(false);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const [error, setError] = useState("");

  const recogniserRef = useRef<SpeechRecognitionLike | null>(null);
  const wantListening = useRef(false);
  const onFinalRef = useRef(onFinal);
  onFinalRef.current = onFinal;

  useEffect(() => {
    setSupported(getRecogniser() !== null);
  }, []);

  const stop = useCallback(() => {
    wantListening.current = false;
    setListening(false);
    setInterim("");
    try {
      recogniserRef.current?.stop();
    } catch {
      /* already stopped */
    }
  }, []);

  const start = useCallback(() => {
    const Recogniser = getRecogniser();
    if (!Recogniser) {
      setError("This browser does not support speech recognition. Use Chrome or Edge.");
      return;
    }

    setError("");
    wantListening.current = true;

    const recogniser = new Recogniser();
    recogniser.continuous = true;
    recogniser.interimResults = true;
    recogniser.lang = "en-US";

    recogniser.onstart = () => setListening(true);

    recogniser.onresult = (event: any) => {
      let pending = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const text = String(result[0]?.transcript ?? "").trim();
        if (!text) continue;
        if (result.isFinal) {
          setInterim("");
          onFinalRef.current(text);
        } else {
          pending += `${text} `;
        }
      }
      if (pending) setInterim(pending.trim());
    };

    recogniser.onerror = (event: any) => {
      const code = String(event?.error ?? "unknown");
      if (code === "no-speech" || code === "aborted") return;
      setError(
        code === "not-allowed"
          ? "Microphone access was denied. Allow it in your browser settings."
          : `Speech recognition error: ${code}`,
      );
      wantListening.current = false;
      setListening(false);
    };

    recogniser.onend = () => {
      setListening(false);
      // Chrome ends the session periodically; restart while still wanted.
      if (wantListening.current) {
        try {
          recogniser.start();
        } catch {
          wantListening.current = false;
        }
      }
    };

    recogniserRef.current = recogniser;
    try {
      recogniser.start();
    } catch (exc) {
      setError(String(exc));
      wantListening.current = false;
    }
  }, []);

  useEffect(
    () => () => {
      wantListening.current = false;
      try {
        recogniserRef.current?.abort();
      } catch {
        /* nothing to abort */
      }
    },
    [],
  );

  return { supported, listening, interim, error, start, stop, toggle: () => (listening ? stop() : start()) };
}
