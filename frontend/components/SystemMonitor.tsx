"use client";

import { Cpu, HardDrive, MemoryStick, Monitor, Zap } from "lucide-react";
import { useNexusStore } from "@/stores/useNexusStore";

function Meter({
  label,
  value,
  detail,
  icon: Icon,
}: {
  label: string;
  value: number;
  detail: string;
  icon: React.ElementType;
}) {
  const clamped = Math.max(0, Math.min(100, value));
  const tone =
    clamped > 88 ? "bg-signal-risk" : clamped > 70 ? "bg-signal-warn" : "bg-cortex";

  return (
    <div>
      <div className="flex items-center justify-between text-[11px]">
        <span className="flex items-center gap-1.5 text-slate-400">
          <Icon className="h-3 w-3" />
          {label}
        </span>
        <span className="font-mono text-slate-500">{detail}</span>
      </div>
      <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-void-750">
        <div
          className={`h-full rounded-full ${tone} transition-[width] duration-500`}
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  );
}

export default function SystemMonitor() {
  const stats = useNexusStore((s) => s.systemStats);
  const activeWindow = useNexusStore((s) => s.activeWindow);

  const cpu = stats?.cpu_percent ?? 0;
  const memory = stats?.memory;
  const disk = stats?.disk;
  const gpu = stats?.gpu;

  return (
    <div className="glass space-y-3.5 rounded-xl p-4">
      <span className="panel-title">System</span>

      <Meter label="CPU" value={cpu} detail={`${cpu.toFixed(0)}%`} icon={Cpu} />

      <Meter
        label="Memory"
        value={memory?.percent ?? 0}
        detail={memory ? `${memory.used_gb.toFixed(1)} / ${memory.total_gb.toFixed(0)} GB` : "—"}
        icon={MemoryStick}
      />

      <Meter
        label="Disk"
        value={disk?.percent ?? 0}
        detail={disk ? `${disk.free_gb.toFixed(0)} GB free` : "—"}
        icon={HardDrive}
      />

      {gpu?.available && (
        <Meter
          label="GPU"
          value={gpu.utilisation_percent ?? 0}
          detail={`${(gpu.utilisation_percent ?? 0).toFixed(0)}% · ${gpu.temperature_c ?? "—"}°C`}
          icon={Zap}
        />
      )}

      <div className="space-y-1 border-t border-white/[0.06] pt-3">
        <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <Monitor className="h-3 w-3" />
          Foreground
        </div>
        <p className="truncate text-xs text-slate-300" title={activeWindow?.title}>
          {activeWindow?.title || "—"}
        </p>
        <p className="truncate font-mono text-[10px] text-slate-600">
          {activeWindow?.process_name || "no observation yet"}
        </p>
      </div>

      {stats?.process_count !== undefined && (
        <p className="font-mono text-[10px] text-slate-600">
          {stats.process_count} processes running
        </p>
      )}
    </div>
  );
}
