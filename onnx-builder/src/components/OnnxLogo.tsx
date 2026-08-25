import React from 'react';

interface OnnxLogoProps {
  className?: string;
  size?: number;
  animated?: boolean;
}

export const OnnxLogo: React.FC<OnnxLogoProps> = ({ 
  className = '', 
  size = 220,
  animated = true
}) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 500 500"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
    >
      <defs>
        {/* Center Main Sphere Gradient */}
        <radialGradient
          id="cyberCenterSphere"
          cx="40%"
          cy="35%"
          r="65%"
          fx="35%"
          fy="30%"
        >
          <stop offset="0%" stopColor="#2e7dff" />
          <stop offset="40%" stopColor="#1a5fe6" />
          <stop offset="75%" stopColor="#0a3bb8" />
          <stop offset="100%" stopColor="#05248a" />
        </radialGradient>

        {/* Satellite Node Glow & Fill Gradients */}
        <radialGradient id="cyberNodeGrad" cx="35%" cy="35%" r="65%">
          <stop offset="0%" stopColor="#5ce1e6" />
          <stop offset="60%" stopColor="#00b4d8" />
          <stop offset="100%" stopColor="#0077b6" />
        </radialGradient>

        <radialGradient id="cyberNodeGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#00f0ff" stopOpacity="0.8" />
          <stop offset="60%" stopColor="#0077b6" stopOpacity="0.3" />
          <stop offset="100%" stopColor="#0077b6" stopOpacity="0" />
        </radialGradient>

        {/* Ambient Glow Filter */}
        <filter id="cyberGlow" x="-30%" y="-30%" width="160%" height="160%">
          <feDropShadow dx="0" dy="0" stdDeviation="14" floodColor="#00b4d8" floodOpacity="0.55" />
          <feDropShadow dx="0" dy="0" stdDeviation="28" floodColor="#0052cc" floodOpacity="0.3" />
        </filter>

        {/* Text Drop Shadow */}
        <filter id="cyberTextShadow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="1" dy="3" stdDeviation="3" floodColor="#001859" floodOpacity="0.85" />
        </filter>
      </defs>

      {/* Main Logo Container */}
      <g filter="url(#cyberGlow)">
        
        {/* =========================================================================
            1. CYBER DASHED ORBITAL RING & SATELLITE NODES (Matching Image 1)
            ========================================================================= */}
        <g className={animated ? "animate-[spin_28s_linear_infinite] origin-center" : ""}>
          
          {/* Dashed Orbital Track Line */}
          <circle
            cx="250"
            cy="250"
            r="184"
            stroke="#0096c7"
            strokeWidth="3"
            strokeDasharray="10 10"
            strokeOpacity="0.75"
          />

          {/* 6 Satellite Glowing Nodes (x,y calculated at r=184) */}
          {/* Node 1: Top (270 deg: 250, 66) */}
          <g>
            <circle cx="250" cy="66" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="250" cy="66" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>

          {/* Node 2: Top-Right (330 deg: 409.3, 158) */}
          <g>
            <circle cx="409.3" cy="158" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="409.3" cy="158" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>

          {/* Node 3: Bottom-Right (30 deg: 409.3, 342) */}
          <g>
            <circle cx="409.3" cy="342" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="409.3" cy="342" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>

          {/* Node 4: Bottom (90 deg: 250, 434) */}
          <g>
            <circle cx="250" cy="434" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="250" cy="434" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>

          {/* Node 5: Bottom-Left (150 deg: 90.7, 342) */}
          <g>
            <circle cx="90.7" cy="342" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="90.7" cy="342" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>

          {/* Node 6: Top-Left (210 deg: 90.7, 158) */}
          <g>
            <circle cx="90.7" cy="158" r="28" fill="url(#cyberNodeGlow)" />
            <circle cx="90.7" cy="158" r="16" fill="url(#cyberNodeGrad)" stroke="#ffffff" strokeWidth="2.5" />
          </g>
        </g>


        {/* =========================================================================
            2. CENTER BLUE 3D SPHERE WITH GLOWING CYAN RIM (Radius = 124)
            ========================================================================= */}
        {/* Soft Ambient Rim Halo */}
        <circle
          cx="250"
          cy="250"
          r="126"
          stroke="#48cae4"
          strokeWidth="3.5"
          strokeOpacity="0.85"
        />

        {/* Center Blue Sphere */}
        <circle
          cx="250"
          cy="250"
          r="123"
          fill="url(#cyberCenterSphere)"
        />


        {/* =========================================================================
            3. PERFECTLY POSITIONED N^X TYPOGRAPHY
            (White Bold Italic N, with X perfectly aligned at upper-right shoulder)
            ========================================================================= */}
        <g filter="url(#cyberTextShadow)">
          
          {/* Main 'N' (White Bold Italic Vector) */}
          <path
            d="M 172 308 L 198 192 L 226 192 L 248 252 L 262 192 L 290 192 L 264 308 L 236 308 L 214 248 L 200 308 Z"
            fill="#FFFFFF"
          />

          {/* Superscript 'X' (White/Cyan-tinted, Top level with top of N) */}
          <path
            d="M 294 192 L 311 218 L 295 245 L 311 245 L 320 228 L 330 245 L 346 245 L 329 218 L 344 192 L 328 192 L 320 207 L 310 192 Z"
            fill="#48cae4"
          />
        </g>

      </g>
    </svg>
  );
};
