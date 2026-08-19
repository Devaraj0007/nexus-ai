"use client";

import { useCallback, useEffect, useRef } from "react";
import { useNexusStore } from "@/stores/useNexusStore";
import type { WSFrame } from "@/types";

const RECONNECT_MS = 2000;

function socketUrl(): string {
  const backend = process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";
  return backend.replace(/^http/, "ws") + "/ws";
}

/** Owns the single WebSocket connection and pushes frames into the store. */
export function useWebSocket() {
  const socketRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const closedByUs = useRef(false);

  const handleFrame = useNexusStore((s) => s.handleFrame);
  const setConnectionStatus = useNexusStore((s) => s.setConnectionStatus);

  //: True once we have been connected at least once, so a later drop reads as
  //  "reconnecting" rather than a first-time "connecting".
  const hadConnection = useRef(false);

  const connect = useCallback(() => {
    if (socketRef.current?.readyState === WebSocket.OPEN) return;

    setConnectionStatus(hadConnection.current ? "reconnecting" : "connecting");

    let socket: WebSocket;
    try {
      socket = new WebSocket(socketUrl());
    } catch {
      timerRef.current = setTimeout(connect, RECONNECT_MS);
      return;
    }
    socketRef.current = socket;

    socket.onopen = () => {
      hadConnection.current = true;
      setConnectionStatus("online");
    };

    socket.onmessage = (event) => {
      try {
        handleFrame(JSON.parse(event.data) as WSFrame);
      } catch {
        /* ignore malformed frames */
      }
    };

    socket.onclose = () => {
      socketRef.current = null;
      if (closedByUs.current) {
        setConnectionStatus("offline");
      } else {
        setConnectionStatus("reconnecting");
        timerRef.current = setTimeout(connect, RECONNECT_MS);
      }
    };

    socket.onerror = () => socket.close();
  }, [handleFrame, setConnectionStatus]);

  useEffect(() => {
    closedByUs.current = false;
    connect();
    return () => {
      closedByUs.current = true;
      if (timerRef.current) clearTimeout(timerRef.current);
      socketRef.current?.close();
      socketRef.current = null;
    };
  }, [connect]);

  const send = useCallback((payload: Record<string, unknown>) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }, []);

  return { send };
}
