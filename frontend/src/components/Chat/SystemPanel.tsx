import { useState, useEffect, useCallback } from 'react';
import {
  Zap,
  Activity,
  Thermometer,
  TrendingDown,
  Cloud,
  HardDrive,
  Hash,
  X,
  Laptop,
  Award,
} from 'lucide-react';
import { useAppStore } from '../../lib/store';
import { getBase, authHeaders } from '../../lib/api';

interface EnergyData {
  total_energy_j?: number;
  energy_per_token_j?: number;
  avg_power_w?: number;
  cpu_temp_c?: number | null;
  gpu_temp_c?: number | null;
}

interface TelemetryStats {
  total_requests?: number;
  total_tokens?: number;
}

interface ConnectedDeviceEntry {
  id?: string;
  name?: string;
  status?: string;
  last_seen?: string | number;
  requests?: number;
  last_model?: string;
}

interface AiLeaderboardEntry {
  model?: string;
  successes?: number;
  failures?: number;
  success_rate?: number;
  avg_latency_ms?: number;
  status?: string;
}

interface DevicesLeaderboardData {
  devices?: ConnectedDeviceEntry[];
  ai_leaderboard?: AiLeaderboardEntry[];
}

const CLOUD_PRICING = [
  { name: 'GPT-5.6 Sol', input: 5.00, output: 30.00, primary: true },
  { name: 'Claude Fable 5', input: 10.00, output: 50.00, primary: false },
  { name: 'Gemini 3.1 Pro', input: 2.00, output: 12.00, primary: false },
];

export function SystemPanel() {
  const savings = useAppStore((s) => s.savings);
  const toggleSystemPanel = useAppStore((s) => s.toggleSystemPanel);
  const liveEnergy = useAppStore((s) => s.liveEnergy);
  const [energy, setEnergy] = useState<EnergyData | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryStats | null>(null);
  const [devicesBoard, setDevicesBoard] = useState<DevicesLeaderboardData | null>(null);

  const fetchData = useCallback(async () => {
    try {
      const base = getBase();
      const [energyRes, telRes, lbRes] = await Promise.allSettled([
        fetch(`${base}/v1/telemetry/energy`, { headers: authHeaders() }).then((r) => (r.ok ? r.json() : null)),
        fetch(`${base}/v1/telemetry/stats`, { headers: authHeaders() }).then((r) => (r.ok ? r.json() : null)),
        fetch(`${base}/v1/devices/leaderboard`, { headers: authHeaders() }).then((r) => (r.ok ? r.json() : null)),
      ]);
      if (energyRes.status === 'fulfilled' && energyRes.value) {
        setEnergy(energyRes.value as EnergyData);
      }
      if (telRes.status === 'fulfilled' && telRes.value) {
        setTelemetry(telRes.value as TelemetryStats);
      }
      if (lbRes.status === 'fulfilled' && lbRes.value) {
        setDevicesBoard(lbRes.value as DevicesLeaderboardData);
      }
    } catch {
      // best-effort
    }
  }, []);

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 3000);
    return () => clearInterval(interval);
  }, [fetchData]);

  // Re-fetch energy/telemetry when savings updates (after a chat message)
  useEffect(() => {
    if (savings) fetchData();
  }, [savings, fetchData]);

  const promptK = (savings?.total_prompt_tokens ?? 0) / 1000;
  const completionK = (savings?.total_completion_tokens ?? 0) / 1000;

  return (
    <div
      className="flex flex-col h-full overflow-y-auto"
      style={{
        width: 280,
        minWidth: 280,
        background: 'var(--color-bg)',
        borderLeft: '1px solid var(--color-border)',
      }}
    >
      {/* Header */}
      <div
        className="flex items-center justify-between px-4 py-3 shrink-0"
        style={{ borderBottom: '1px solid var(--color-border)' }}
      >
        <span className="text-xs font-semibold tracking-wide uppercase" style={{ color: 'var(--color-text-secondary)' }}>
          System
        </span>
        <button
          onClick={toggleSystemPanel}
          className="p-1 rounded-md transition-colors cursor-pointer"
          style={{ color: 'var(--color-text-tertiary)' }}
          title="Close panel"
        >
          <X size={14} />
        </button>
      </div>

      <div className="flex flex-col gap-4 p-4">
        {/* Session Stats */}
        <section>
          <h4 className="text-[11px] font-medium uppercase tracking-wide mb-2" style={{ color: 'var(--color-text-tertiary)' }}>
            Session
          </h4>
          <div className="grid grid-cols-2 gap-2">
            <MiniStat icon={Hash} label="Requests" value={String(savings?.total_calls ?? telemetry?.total_requests ?? 0)} />
            <MiniStat icon={Hash} label="Output Tokens" value={formatNumber(savings?.total_completion_tokens ?? telemetry?.total_tokens ?? 0)} />
          </div>
        </section>

        {/* Device */}
        <section>
          <h4 className="text-[11px] font-medium uppercase tracking-wide mb-2" style={{ color: 'var(--color-text-tertiary)' }}>
            Device
          </h4>
          <div className="grid grid-cols-2 gap-2">
            {energy?.cpu_temp_c != null && (
              <MiniStat icon={Thermometer} label="CPU Temp" value={String(Math.round(energy.cpu_temp_c))} unit="°C" />
            )}
            {energy?.gpu_temp_c != null && (
              <MiniStat icon={Thermometer} label="GPU Temp" value={String(Math.round(energy.gpu_temp_c))} unit="°C" />
            )}
            <MiniStat
              icon={Zap}
              label="Power"
              value={(liveEnergy?.power_w ?? energy?.avg_power_w ?? 0).toFixed(1)}
              unit="W"
            />
            <MiniStat
              icon={Activity}
              label="Energy"
              value={(
                ((liveEnergy?.energy_j ?? energy?.total_energy_j ?? 0) / 1000)
              ).toFixed(1)}
              unit="kJ"
            />
          </div>
        </section>


        {/* Cost Comparison */}
        <section>
          <h4 className="text-[11px] font-medium uppercase tracking-wide mb-2" style={{ color: 'var(--color-text-tertiary)' }}>
            Cost Comparison
          </h4>

          {/* Local */}
          <div
            className="flex items-center gap-2 rounded-lg px-3 py-2 mb-2"
            style={{ background: 'var(--color-accent-subtle)', border: '1px solid var(--color-accent)' }}
          >
            <HardDrive size={14} style={{ color: 'var(--color-accent)' }} />
            <div className="flex-1 min-w-0">
              <div className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>Local</div>
            </div>
            <div className="text-sm font-semibold" style={{ color: 'var(--color-success)' }}>
              ${(savings?.local_cost ?? 0).toFixed(4)}
            </div>
          </div>

          {/* Cloud providers */}
          <div className="flex flex-col gap-1.5">
            {CLOUD_PRICING.map((provider) => {
              const cost = (promptK * provider.input) / 1000 + (completionK * provider.output) / 1000;
              const saved = cost - (savings?.local_cost ?? 0);
              return (
                <div
                  key={provider.name}
                  className="flex items-center gap-2 rounded-lg px-3 py-2"
                  style={{
                    background: provider.primary ? 'var(--color-bg-secondary)' : 'var(--color-bg-secondary)',
                    border: provider.primary ? '1px solid var(--color-border-accent, var(--color-accent))' : '1px solid transparent',
                  }}
                >
                  <Cloud size={14} style={{ color: 'var(--color-text-tertiary)' }} />
                  <div className="flex-1 min-w-0">
                    <div
                      className="text-xs truncate"
                      style={{
                        color: provider.primary ? 'var(--color-text)' : 'var(--color-text-secondary)',
                        fontWeight: provider.primary ? 500 : 400,
                      }}
                    >
                      {provider.name}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-xs font-mono" style={{ color: 'var(--color-text)' }}>
                      ${cost.toFixed(4)}
                    </div>
                    {saved > 0.0001 && (
                      <div className="text-[9px] flex items-center gap-0.5 justify-end" style={{ color: 'var(--color-success)' }}>
                        <TrendingDown size={8} />
                        ${saved.toFixed(4)}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>


        </section>

        {/* Connected Devices & AI Leaderboard */}
        <section>
          <h4
            className="text-[11px] font-medium uppercase tracking-wide mb-2 flex items-center gap-1.5"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <Laptop size={11} style={{ color: 'var(--color-accent)' }} />
            Connected Devices
          </h4>

          {(() => {
            const devices = Array.isArray(devicesBoard?.devices) ? devicesBoard.devices : [];
            if (devices.length === 0) {
              return (
                <div
                  className="rounded-lg px-3 py-2 text-[11px]"
                  style={{
                    background: 'var(--color-bg-secondary)',
                    border: '1px solid var(--color-border)',
                    color: 'var(--color-text-tertiary)',
                  }}
                >
                  No active devices recorded yet.
                </div>
              );
            }
            return (
              <div className="flex flex-col gap-1.5">
                {devices.map((dev, idx) => {
                  const status = (dev.status || 'idle').toLowerCase();
                  const isOnline = status === 'online' || status === 'active';
                  return (
                    <div
                      key={dev.id || dev.name || idx}
                      className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-2"
                      style={{
                        background: 'var(--color-bg-secondary)',
                        border: '1px solid var(--color-border)',
                      }}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5">
                          <span
                            className="inline-block w-1.5 h-1.5 rounded-full shrink-0"
                            style={{ background: isOnline ? '#22c55e' : '#f59e0b' }}
                          />
                          <span className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
                            {dev.name || dev.id || 'Device'}
                          </span>
                        </div>
                        {dev.last_model && (
                          <div className="text-[10px] truncate mt-0.5 pl-3" style={{ color: 'var(--color-text-tertiary)' }}>
                            {dev.last_model}
                          </div>
                        )}
                      </div>
                      <div className="text-right shrink-0">
                        <span
                          className="text-[9px] uppercase px-1.5 py-0.5 rounded-full font-medium"
                          style={{
                            background: isOnline ? 'rgba(34, 197, 94, 0.14)' : 'var(--color-bg-tertiary)',
                            color: isOnline ? '#22c55e' : 'var(--color-text-tertiary)',
                          }}
                        >
                          {isOnline ? 'online' : 'idle'}
                        </span>
                        <div className="text-[10px] mt-0.5 font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
                          {dev.requests ?? 0} req
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })()}
        </section>

        <section>
          <h4
            className="text-[11px] font-medium uppercase tracking-wide mb-2 flex items-center gap-1.5"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <Award size={11} style={{ color: 'var(--color-accent)' }} />
            AI Leaderboard
          </h4>

          {(() => {
            const models = Array.isArray(devicesBoard?.ai_leaderboard) ? devicesBoard.ai_leaderboard : [];
            if (models.length === 0) {
              return (
                <div
                  className="rounded-lg px-3 py-2 text-[11px]"
                  style={{
                    background: 'var(--color-bg-secondary)',
                    border: '1px solid var(--color-border)',
                    color: 'var(--color-text-tertiary)',
                  }}
                >
                  Model performance stats will appear after requests.
                </div>
              );
            }
            return (
              <div className="flex flex-col gap-1.5">
                {models.slice(0, 6).map((m, idx) => {
                  const rawRate = typeof m.success_rate === 'number' ? m.success_rate : 100;
                  const pct = rawRate <= 1 ? Math.round(rawRate * 100) : Math.round(rawRate);
                  const lat = typeof m.avg_latency_ms === 'number' ? Math.round(m.avg_latency_ms) : null;
                  return (
                    <div
                      key={m.model || idx}
                      className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-2"
                      style={{
                        background: idx === 0 ? 'var(--color-accent-subtle)' : 'var(--color-bg-secondary)',
                        border: idx === 0 ? '1px solid var(--color-accent)' : '1px solid var(--color-border)',
                      }}
                    >
                      <div className="flex items-center gap-1.5 min-w-0 flex-1">
                        <span
                          className="text-[10px] font-mono font-semibold w-4 shrink-0"
                          style={{ color: idx === 0 ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }}
                        >
                          #{idx + 1}
                        </span>
                        <span className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
                          {m.model || 'unknown'}
                        </span>
                      </div>
                      <div className="text-right shrink-0 text-[10px] font-mono" style={{ color: 'var(--color-text-secondary)' }}>
                        <span>{pct}%</span>
                        {lat != null && (
                          <span className="ml-1.5" style={{ color: 'var(--color-text-tertiary)' }}>
                            {lat}ms
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })()}
        </section>
      </div>
    </div>
  );
}

function MiniStat({
  icon: Icon,
  label,
  value,
  unit,
}: {
  icon: typeof Zap;
  label: string;
  value: string;
  unit?: string;
}) {
  return (
    <div
      className="rounded-lg px-2.5 py-2"
      style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
    >
      <div className="flex items-center gap-1 mb-0.5">
        <Icon size={10} style={{ color: 'var(--color-accent)' }} />
        <span className="text-[10px]" style={{ color: 'var(--color-text-tertiary)' }}>
          {label}
        </span>
      </div>
      <div className="text-sm font-semibold" style={{ color: 'var(--color-text)' }}>
        {value}
        {unit && (
          <span className="text-[10px] font-normal ml-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
            {unit}
          </span>
        )}
      </div>
    </div>
  );
}

function formatNumber(n: number): string {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
  return String(n);
}
