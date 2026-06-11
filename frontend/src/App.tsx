import React, { useState, useRef } from 'react';
import { UploadCloud, Activity, CheckCircle2, AlertCircle, ChevronRight } from 'lucide-react';
import elitePercentiles from './elite_percentiles.json';
import eliteBenchmarks from './elite_benchmark.json';

type AppState = 'IDLE' | 'PROCESSING' | 'SUCCESS' | 'ERROR';

interface Metrics {
  head_stability: number;
  max_hand_speed: number;
  spine_lean: number;
  base_width: number;
}

interface ProcessedResult {
  status: string;
  original_video_url?: string;
  debug_video_url?: string;
  head_stability_swing: number;
  max_hand_speed_swing: number;
  spine_lean_deg: number;
  base_width: number;
}

function getBand(metricName: keyof Metrics, value: number) {
  const percentiles = (elitePercentiles as any)[metricName];
  if (!percentiles) return 'average';
  
  if (metricName === 'head_stability') {
      if (value <= percentiles.p25) return 'elite';
      if (value <= percentiles.p50) return 'good';
      if (value <= percentiles.p75) return 'average';
      return 'poor';
  } else if (metricName === 'max_hand_speed' || metricName === 'base_width') {
      if (value >= percentiles.p75) return 'elite';
      if (value >= percentiles.p50) return 'good';
      if (value >= percentiles.p25) return 'average';
      return 'poor';
  } else if (metricName === 'spine_lean') {
      if (value >= percentiles.p25 && value <= percentiles.p75) return 'elite';
      if ((value >= percentiles.p10 && value < percentiles.p25) || (value > percentiles.p75 && value <= percentiles.p90)) return 'good';
      return 'poor';
  }
  return 'average';
}

function MetricCard({ name, value, band, metricKey }: { name: string, value: number, band: string, metricKey: keyof Metrics }) {
  const benchmark = (eliteBenchmarks as any)[metricKey];
  const eliteTarget = benchmark ? benchmark.median : null;
  
  return (
    <div className="card">
      <h3 style={{ color: 'var(--text-muted)', fontSize: '0.875rem', marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
        {name}
      </h3>
      <div className="flex-between" style={{ marginBottom: '1rem' }}>
        <span style={{ fontSize: '2rem', fontWeight: 'bold' }}>
          {metricKey === 'spine_lean' ? value.toFixed(1) + '°' : value.toFixed(4)}
        </span>
        <span className={`badge badge-${band}`}>
          {band === 'poor' ? 'Needs Imp.' : band}
        </span>
      </div>
      <div style={{ fontSize: '0.875rem', color: 'var(--text-muted)' }}>
        Elite Target: <span style={{ color: 'var(--text-main)' }}>
          {eliteTarget ? (metricKey === 'spine_lean' ? eliteTarget.toFixed(1) + '°' : eliteTarget.toFixed(4)) : 'N/A'}
        </span>
      </div>
    </div>
  );
}

export default function App() {
  const [appState, setAppState] = useState<AppState>('IDLE');
  const [result, setResult] = useState<ProcessedResult | null>(null);
  const [errorMsg, setErrorMsg] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = async (file: File) => {
    if (!file) return;
    setAppState('PROCESSING');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
      // In production, configure exact API URL. For local, we assume server runs on port 8000
      const response = await fetch('http://localhost:8000/analyze-swing', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || 'Failed to process video');
      }

      const data = await response.json();
      
      if (data.status === 'REJECTED') {
        throw new Error(`Video Rejected: ${data.reason}`);
      }

      setResult(data);
      setAppState('SUCCESS');
    } catch (err: any) {
      console.error(err);
      setErrorMsg(err.message || 'An unknown error occurred');
      setAppState('ERROR');
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  return (
    <div>
      <header className="flex-between" style={{ marginBottom: '3rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <div style={{ width: '32px', height: '32px', background: 'var(--accent-primary)', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#000', fontWeight: 'bold' }}>
            CA
          </div>
          <h1 style={{ fontSize: '1.25rem' }}>CricAI</h1>
        </div>
        <nav>
          <button className="btn" onClick={() => { setAppState('IDLE'); setResult(null); }}>New Analysis</button>
        </nav>
      </header>

      <main>
        {appState === 'IDLE' && (
          <div style={{ textAlign: 'center', maxWidth: '600px', margin: '0 auto', paddingTop: '4rem' }}>
            <h2 style={{ fontSize: '2.5rem', marginBottom: '1rem' }}>Elite Biomechanics Engine</h2>
            <p style={{ fontSize: '1.125rem', marginBottom: '3rem' }}>
              Upload your batting swing to instantly compare your mechanics against Virat Kohli, Joe Root, and Steve Smith.
            </p>
            
            <div 
              className="upload-zone"
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <UploadCloud className="upload-icon" />
              <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>Drag & Drop your video</h3>
              <p>or click to browse (.mp4, .mov)</p>
              <input 
                type="file" 
                ref={fileInputRef} 
                style={{ display: 'none' }} 
                accept="video/mp4,video/quicktime"
                onChange={(e) => {
                  if (e.target.files?.length) {
                    handleFileUpload(e.target.files[0]);
                  }
                }}
              />
            </div>
          </div>
        )}

        {appState === 'PROCESSING' && (
          <div style={{ textAlign: 'center', paddingTop: '8rem' }}>
            <div className="spinner"></div>
            <h2>Analyzing Swing...</h2>
            <p style={{ marginTop: '1rem', color: 'var(--accent-secondary)' }}>Extracting 3D pose landmarks and matching phases.</p>
          </div>
        )}

        {appState === 'ERROR' && (
          <div style={{ textAlign: 'center', paddingTop: '8rem' }}>
            <AlertCircle style={{ width: '48px', height: '48px', color: 'var(--accent-danger)', margin: '0 auto 1rem' }} />
            <h2>Analysis Failed</h2>
            <p style={{ marginTop: '1rem' }}>{errorMsg}</p>
            <button className="btn btn-primary" style={{ marginTop: '2rem' }} onClick={() => setAppState('IDLE')}>Try Again</button>
          </div>
        )}

        {appState === 'SUCCESS' && result && (
          <div>
            <div className="flex-between" style={{ marginBottom: '2rem' }}>
              <h2>Swing Diagnostics</h2>
              <div className="badge badge-elite" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <CheckCircle2 size={16} /> Analysis Complete
              </div>
            </div>

            <div className="grid grid-cols-4" style={{ marginBottom: '2rem' }}>
              <MetricCard 
                name="Head Stability" 
                value={result.head_stability_swing} 
                band={getBand('head_stability', result.head_stability_swing)} 
                metricKey="head_stability" 
              />
              <MetricCard 
                name="Max Hand Speed" 
                value={result.max_hand_speed_swing} 
                band={getBand('max_hand_speed', result.max_hand_speed_swing)} 
                metricKey="max_hand_speed" 
              />
              <MetricCard 
                name="Spine Lean" 
                value={result.spine_lean_deg} 
                band={getBand('spine_lean', result.spine_lean_deg)} 
                metricKey="spine_lean" 
              />
              <MetricCard 
                name="Base Width (Exp)" 
                value={result.base_width} 
                band={getBand('base_width', result.base_width)} 
                metricKey="base_width" 
              />
            </div>

            <div className="grid grid-cols-2">
              <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
                <div style={{ padding: '1rem 1.5rem', borderBottom: '1px solid var(--border-color)', background: 'rgba(0,0,0,0.2)' }}>
                  <h3 style={{ fontSize: '1rem' }}>Original Video</h3>
                </div>
                <div className="video-container">
                  {result.original_video_url ? (
                    <video src={`http://localhost:8000${result.original_video_url}`} controls loop muted />
                  ) : (
                    <div className="flex-center" style={{ height: '100%', color: 'var(--text-muted)' }}>Video not available</div>
                  )}
                </div>
              </div>

              <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
                <div style={{ padding: '1rem 1.5rem', borderBottom: '1px solid var(--border-color)', background: 'rgba(0,0,0,0.2)' }}>
                  <h3 style={{ fontSize: '1rem' }}>Annotated Skeleton</h3>
                </div>
                <div className="video-container">
                  {result.debug_video_url ? (
                    <video src={`http://localhost:8000${result.debug_video_url}`} controls loop autoPlay muted />
                  ) : (
                    <div className="flex-center" style={{ height: '100%', color: 'var(--text-muted)' }}>Skeleton not available</div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
