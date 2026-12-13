/* Interactive figures. No build step or dependencies.
 * Each drawing uses a 400 × 240 design grid. It stays legible in a phone column.
 * Numeric examples from measurements are marked and separated from schematics.
 */
(() => {
  'use strict';
  const ink = '#16233a', grey = '#506079', line = '#c6ceda', blue = '#2157d5';
  const sky = '#dae6ff', pale = '#edf2fe', orange = '#d66435', clay = '#f9decf';
  const white = '#fff', teal = '#197772', ash = '#e2e6ed';
  const all = (n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
  const text = (x, y, title, color = ink, size = 14, weight = 550, anchor = 'middle') =>
    `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${title}</text>`;
  const rect = (x,y,w,h,color,rx = 2,stroke = 'none',extra = '') =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}" rx="${rx}" stroke="${stroke}" ${extra}/>`;
  const dot = (x,y,r,c,extra = '') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${extra}/>`;
  const path = (d, c = grey, w = 1.5, extra = '') =>
    `<path d="${d}" fill="none" stroke="${c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="${w}" ${extra}/>`;
  const flow = (d,c = blue) => path(d, c, 1.9, 'class="lf-flow"');
  const arrow = (x,y,deg = 0,c = blue) =>
    `<path transform="translate(${x} ${y}) rotate(${deg})" fill="${c}" d="M0 0L-9 4L-7 0L-9 -4Z"/>`;
  const wave = i => `class="lf-wave" style="animation-delay: -${i * .09}s"`;
  const pulse = 'class="lf-signal"';
  const bar = (x,y,total,ratio,c,h = 10) =>
    rect(x,y,total,h,ash,h / 2) + rect(x,y,total * ratio,h,c,h / 2,'none','class="lf-load"');
  const box = (x,y,w,h,label,tint = sky,c = blue) =>
    rect(x,y,w,h,tint,5) + text(x+w/2,y+h/2+5,label,c,14,600);
  const camera = (x,y,angle,c,s = 1) =>
    `<g transform="translate(${x} ${y}) rotate(${angle}) scale(${s})">` +
    path('M0 0L-11 -17L11 -17Z M-11 -17L-7 -22H7L11 -17',c,1.5) + dot(0,0,2.7,c) + '</g>';

  // Three projections of the same small 3D model. Its faces can also be
  // sampled as a point cloud, so every view refers to the same landmarks.
  function house(cx,cy,angle,scale,cloud = false) {
    const ca = Math.cos(angle), sa = Math.sin(angle);
    const project = ([x,y,z]) => [
      +(cx + scale * (x * ca - z * sa)).toFixed(1),
      +(cy + scale * (.32 * (z * ca + x * sa) - .95 * y)).toFixed(1)
    ];
    let drawing = '';
    function face(c,...v) {
      const p = v.map(project);
      if (!cloud) {
        drawing += `<polygon points="${p.join(' ')}" fill="${c}"/>`;
        return;
      }
      const [a,b,d,e = d] = p;
      const mix = (u,v,t) => u.map((n,k) => n + (v[k]-n)*t);
      const samples = (u,v) => Math.max(1,Math.ceil(Math.hypot(u[0]-v[0],u[1]-v[1])/4));
      const cols = samples(a,b), rows = Math.max(samples(b,d),samples(a,e));
      const dots = all(cols+1,i=>all(rows+1,j=>{
        const q = mix(mix(a,b,i/cols),mix(e,d,i/cols),j/rows);
        return `M${q[0].toFixed(1)} ${q[1].toFixed(1)}h.01`;
      }));
      drawing += path(dots,c,2.8);
    }
    const wall = (x,y,w,h,c) => face(c,[x,y,.96],[x+w,y,.96],[x+w,y+h,.96],[x,y+h,.96]);
    const side = angle < 0 ? -1.45 : 1.45;
    face('#b5ceaf',[-2.25,0,-1.4],[2.25,0,-1.4],[2.25,0,1.4],[-2.25,0,1.4]);
    face('#e3b677',[side,0,.95],[side,0,-.95],[side,1.65,-.95],[side,1.65,.95]);
    face('#e3b677',[side,1.65,.95],[side,1.65,-.95],[side,2.6,0]);
    wall(-1.45,0,2.9,1.65,cloud ? '#cd9b60' : '#fff1c9');
    wall(-1.13,.53,.7,.72,'#254564');
    wall(-.82,.53,.06,.72,'#fbf1d8');
    wall(-1.13,.88,.7,.05,'#fbf1d8');
    wall(.06,0,.57,1.25,'#165153');
    wall(.82,.53,.38,.72,'#254564');
    face('#993d26',[-1.55,1.57,1.06],[1.55,1.57,1.06],[1.55,1.72,1.06],[-1.55,1.72,1.06]);
    face('#de7442',[-1.55,1.72,1.06],[1.55,1.72,1.06],[1.55,2.67,0],[-1.55,2.67,0]);
    for (const x of [-1.92,1.92]) {
      const z = x < 0 ? .2 : .5;
      face('#51806a',[x-.42,.05,z],[x+.42,.05,z],[x,1.6,z]);
      face('#225d50',[x,.05,z],[x+.42,.05,z],[x,1.6,z]);
    }
    return drawing;
  }

  function orbit(t) {
    const a = .51 + .23*Math.sin(t);
    const x = 200 - 40*.67*Math.sin(a), y = 145+40*(.32*.67*Math.cos(a)-.95*2.07);
    return house(200,145,a,40,true) +
      all(3,j=>{
        const angle = (j-1)*.77 - (a-.51);
        const u = 200 + 175*Math.sin(angle), v = 145 + 62*Math.cos(angle);
        const turn = Math.atan2(x-u,v-y)*180/Math.PI;
        return flow(`M${u} ${v}L${x} ${y}`,blue) + camera(u,v,turn,ink,1.15);
      }) + dot(x,y,4,orange);
  }

  function loop(i) {
    if (i===4) return (
      text(200,28,'One trip through the network',ink,16,650) +
      box(18,69,88,51,'Original') + box(138,69,103,51,'Fuse',pale) +
      box(272,69,111,51,'24 pairs',ink,white) +
      flow('M106 94H135') + arrow(136,94) + flow('M241 94H269') + arrow(270,94) +
      box(204,161,110,38,'New state',clay,'#9f421b') +
      flow('M328 121V172Q328 180 318 180',orange) + arrow(315,180,180,orange) +
      flow('M204 180H132Q122 180 122 170V145Q122 135 132 135H181Q190 135 190 125',orange) +
      arrow(190,121,-90,orange) + text(61,142,'Fixed',grey,13) +
      text(200,226,'Pass 2 onward  ·  same weights each time',grey,14)
    );
    if (i===5) return (
      text(200,27,'Cameras + depth → 3D points',ink,16,650) +
      '<g class="lf-projection">' + orbit(0) + '</g>'
    );
    const labels = ['One house, three viewpoints','DINOv3  ·  one encoding per image',
                    'Attention inside each view','Attention across views'];
    const notes = ['Overlapping views', 'Each 16 × 16 patch becomes a token',
                   'Local features pick up context', 'Patches can compare the same roof'];
    return text(200,30,labels[i],ink,16,650) + all(3,j=>{
      const x = 74+j*126, a = (j-1)*.59;
      let view = rect(x-58,67,116,96,'#cae2ec',4) +
        dot(x+35,85,8,'#fff3d2') + rect(x-58,125,116,38,'#85a697') + '<g class="lf-projection">' + house(x,137,a,21) + '</g>';
      if (i) {
        view += all(5,k=>path(`M${x-58+116*(k+1)/6} 67v96`,white,.85)) +
          all(4,k=>path(`M${x-58} ${67+96*(k+1)/5}h116`,white,.85));
        view += dot(x-47,177,4,orange) + all(16,k=>dot(x-36+k*5.2,177,1.95,grey));
      } else view += text(x,186,`View ${j+1}`,grey);
      if (i >= 2) {
        const u = x + (j===2 ? -9.7 : 9.7);
        if (i===2) for (const [dx,dy] of [[-1,1],[0,-1],[2,1],[-2,2],[1,2]]) {
          const xx = u + dx*19.33, yy = 96+dy*19.2;
          view += flow(`M${u} 96L${xx} ${yy}`) + dot(xx,yy,3.8,blue,wave(dy));
        }
        view += rect(u-9,87,18,18,'none',1,ink,'stroke-width="2"') + dot(u,96,5,orange,pulse);
      }
      return view;
    }) + (i===3 ? flow('M84 95Q147 8 210 95Q264 8 316 95') : '') +
      text(200,219,notes[i],grey,14);
  }
  const figures = {
    loop: {
      name:'How LoopMap reconstructs a scene',
      draw:loop,
      // Reproject the 3D faces, including the sampled cloud and viewing rays.
      animate(i,frame,t) {
        if (i===5) frame.querySelector('.lf-projection').innerHTML = orbit(t);
        if (i===0) frame.querySelectorAll('.lf-projection').forEach((g,j)=>{
          g.innerHTML = house(74+126*j,137,(j-1)*.59+.2*Math.sin(t),21);
        });
      },
      steps:[
        ['Input views','Start with overlapping images. The network has to work out where each camera stood and how far away each visible surface was.'],
        ['Encode once','DINOv3 turns patches into feature vectors. Each image also gets a camera token in orange and 16 register tokens in gray for extra working space.'],
        ['Within a view','A patch can borrow information from other patches in its own photo. A window and a roof together help identify a building.'],
        ['Across views','Each pass runs 24 pairs of within-view and cross-view blocks. Five cross-view blocks exchange only camera and register tokens. The other 19 can match patches.'],
        ['Repeat','The first pass takes the original tokens directly. Later passes mix them with the previous state. By default, LoopMap stops when the latent change falls below 0.2 or it reaches pass 32.'],
        ['Decode once','The camera head estimates the position, orientation and optics of each camera. The depth head estimates distance along its optical axis at each pixel. Together they place points in 3D.']
      ]
    }
  };

  // The tiny grids model selection. Only the labelled probe statistics below
  // come from actual inputs. An attention logit is a score before softmax.
  figures.head = {
    name:'Head-aware attention sampling',
    steps:[
      ['Ask a question','A query describes what a token needs. Keys tell it where to look, and values carry the information it can borrow. Each of 16 attention heads runs a separate search.'],
      ['Protect a head','On a Berlin calibration scene we flagged heads where the top 20% of patches carried over 65% of patch attention. These heads always see every key. The mask stays fixed.'],
      ['Sample patches','For a patch query in an unprotected head, keep one key per group of about eight patches in each image. Keep all camera and register keys. Camera and register queries still see every key.'],
      ['Correct weights','With equal scores, sampling alone gives special tokens much more influence. Add log(8) to each sampled patch score in this example. This restores the weight of the group, though individual values can differ.']
    ],
    draw(i) {
      if (i===3) return text(200,27,'Share of attention on patches',ink,16,650) +
        all(3,j=>{
          const n = [64,8,64][j], y = 55+j*50;
          return text(20,y,['All 64 patches','8 samples','8 samples × 8 weight'][j],ink,14,550,'start') +
            text(380,y,Math.round(100*n/(n+17))+'%',blue,16,650,'end') +
            rect(20,y+10,360,12,orange,2) + rect(20,y+10,360*n/(n+17),12,blue,2,'none','class="lf-load"');
        }) + dot(68,215,5,blue) + text(81,220,'Patches',ink,14,550,'start') +
        dot(193,215,5,orange) + text(206,220,'17 special keys',ink,14,550,'start');
      const chosen = [5,2,4,0,6,1,3,5];
      return text(200,28,['A patch query · one example view','Concentrated head · full search','Broad head · stratified samples'][i],ink,16,650) +
        all(8,j=>{
          const k = i===1 ? [1,2,1,2,3,1,4,1][j] : chosen[j];
          return path(`M57 122L${115+18*k} ${57+18*j}`,i===1&&j<4?orange:blue,i===1&&j<4?2.3:.85,wave(j));
        }) +
        dot(56,122,14,ink) + text(56,127,'Q',white,15,650) +
        text(55,158,'Query',grey,13) +
        all(64,j=>{
          const r = j>>3, k = j%8;
          const hot = i===1 && (r<4 && k>0 && k<4);
          const active = i!==2 || chosen[r]===k;
          return rect(107+18*k,49+18*r,16,16,hot ? '#1547b4' : active ? (i===2?blue:'#93b8fb') : ash,2,'none', active ? wave(j) : '');
        }) +
        all(17,j=>dot(109+8.5*j,205,3.1,orange)) +
        text(319,99,i===2?'8 / 64':'64 / 64',blue,21,650) + text(319,120,'patch keys',grey,14) +
        text(319,161,'17 / 17','#ae461c',21,650) + text(319,182,'special keys',grey,14);
    }
  };

  figures.selection = {
    name:'Other ways to save attention work',
    steps:[
      ['Diverse views','Pick 25 views that spread out in feature space. Every query uses the same set. The bars measure the fraction of patch attention on those views in five middle blocks. The dots are schematic.'],
      ['Nearby views','Pick the 25 views most similar to each query view, including itself. More attention lands on this set. That alone did not guarantee better poses when we tried a practical grouped version.'],
      ['Merge','Group similar patches inside one image. Compute attention on fewer tokens, then expand the result back to the original grid. Two patches that share an update can still have distinct input features.'],
      ['Reuse','Try caching patch updates across passes. In the Berlin probe, projected patch outputs changed almost twice as much in block 15 as in block 0 from pass 2 to pass 4. A stale copy can miss that change.']
    ],
    draw(i) {
      if (i===2) {
        const colors = [blue,orange,teal];
        return text(200,28,'Share updates among similar patches',ink,16,650) +
          all(12,j=>{
            const group = [0,1,0,0,2,1,1,2,0,1,2,2][j], y=53+j*12, y2=65+51*group;
            return path(`M72 ${y}C130 ${y} 131 ${y2} 172 ${y2} M228 ${y2}C269 ${y2} 270 ${y} 328 ${y}`,colors[group],1.25,wave(j)) +
              rect(53,y-4,19,8,colors[group]) + rect(328,y-4,19,8,colors[group]);
          }) + all(3,k=>rect(172,48+k*51,56,34,colors[k],4)+text(200,70+k*51,'× 4',white)) +
          text(61,222,'Original') + text(200,222,'Pooled') + text(339,222,'Expanded');
      }
      if (i===3) return text(200,28,'Berlin · 96 views · patch drift',ink,16,650) +
        all(2,j=>{
          const y = 74+75*j, value = [.213,.416][j];
          return text(26,y,j?'Block 15':'Block 0',ink,15,600,'start') +
            text(374,y,(100*value).toFixed(1)+'%',ink,18,650,'end') +
            bar(26,y+12,348,value/.5,j?orange:blue,15);
        }) + text(26,198,'0%',grey,13,500,'start') + text(374,198,'50%',grey,13,500,'end') +
          text(200,223,'Relative change from pass 2 to pass 4',grey);
      // Synthetic 2D view descriptors, with real Berlin / NYC attention mass
      // from experiments/HUNT.md (job 1966437, 4 passes, matching band).
      const pts = Array.from({length:96},(_,j)=>[23+j%12*15+Math.sin(j*7)*4,55+Math.floor(j/12)*16+Math.cos(j*5)*5]);
      const dist = (a,b) => Math.hypot(pts[a][0]-pts[b][0],pts[a][1]-pts[b][1]);
      const query = 52;
      const chosen = i ? pts.map((_,j)=>j).sort((a,b)=>dist(query,a)-dist(query,b)).slice(0,25) : [0];
      while (chosen.length<25) {
        let best = -1, id;
        for (let j=0;j<pts.length;j++) {
          const d = Math.min(...chosen.map(k=>dist(k,j)));
          if (d>best) {best=d; id=j;}
        }
        chosen.push(id);
      }
      const [qx,qy] = pts[query];
      return text(200,28,'25 selected views out of 96',ink,16,650) +
        all(25,j=>path(`M${qx} ${qy}L${pts[chosen[j]]}`,'#98b3ef',.8,wave(j))) +
        all(96,j=>dot(...pts[j],chosen.includes(j)?4.6:3.25,chosen.includes(j)?blue:line)) +
        dot(qx,qy,8,'none',`stroke="${orange}" stroke-width="2"`) +
        text(108,211,'Example view features',grey,13) +
        all(2,j=>{
          const value = (i?[41.6,40.4]:[24.3,26.1])[j], y=78+61*j;
          return text(223,y,j?'NYC':'Berlin',ink,14,600,'start') +
            text(378,y,value.toFixed(1)+'%',blue,17,650,'end') +
            bar(223,y+10,155,value/100,blue,12);
        }) + text(300,211,'Attention share',grey,13);
    }
  };

  figures.hybrid = {
    name:'Hybrid attention and a dense finish',
    steps:[
      ['Pool early','For early global blocks, keep all the query image’s patch keys. Also add groups of similar keys and values from every image, weighted by group size. Camera and register keys stay separate.'],
      ['Shift the grid','For other unprotected blocks, keep the whole reference image and shift a 3 × 3 sampling window across views. The window repeats every four patches before block 18 and every five after that.'],
      ['Protect matches','Blocks 12, 13, 15 and 16 can see every key. Matching details across views is especially sensitive to missing patches in these blocks. The numbers are zero-based.'],
      ['Finish dense','Once the hybrid stop rule fires, spend one more pass with every global attention block dense. The finishing pass is included in the allowed budget.']
    ],
    draw(i) {
      const titles = ['Early · keep local detail','Grid · sample other views','Matching · full coverage','Final pass · full coverage'];
      return text(200,25,titles[i],ink,16,650) +
        all(3,f=>{
          const x=20+125*f, exact = i>=2 || (i===0 ? f===1 : f===0);
          return text(x+54,51,['Reference','Query view','Other view'][f],grey,14) +
            all(100,j=>{
              const row = j/10|0, col = j%10;
              const kept = exact || (i===1 && row%5<3 && (col+5-f)%5<3);
              return rect(x+11*col,63+11*row,9.6,9.6,kept?blue:ash,1,'none',kept ? wave(col+row+f) : '');
            }) + all(17,j=>dot(x+4+6.25*j,182,2.4,orange)) +
            (i===0 ? all(3,j=>dot(x+30+24*j,199,[6,4,7][j],teal,wave(f+j))) : '');
        }) +
        (i>=2 ? all(24,j=>{
          const special = [2,6,9,14,20].includes(j);
          const full = [12,13,15,16].includes(j) || i===3;
          return rect(21+15*j,195,12,9,special ? orange : full ? blue : line,1);
        }) : '') +
        text(200,226,['Green dots pool similar patches by key','Example · 3 × 3 keys per 5 × 5 tile',
                      'Four blocks protected · five special only','All 19 global blocks restored'][i],grey,14);
    }
  };

  figures.fusion = {
    name:'Kernel fusion inside a transformer block',
    steps:[
      ['Separate work','In a conventional implementation, results from one small GPU operation can travel through device memory before the next operation can use them. The diagram shows one such transfer.'],
      ['Fuse operations','A single Triton kernel normalizes queries and keys, applies the position rotation when needed and writes the result. Computation uses FP32 inside the kernel, then stores BF16 values for attention.'],
      ['Residual update','After attention or the feed-forward layer, scale the update and add it to the previous state in one operation. Floating-point rounding can change the later trajectory.'],
      ['Skip a copy','Five cross-view blocks use only special tokens. Extract the camera and register tokens directly, run their attention and rejoin the untouched patches. This avoids flattening all patches for the split.'],
      ['Reuse kernels','Changing an input size can trigger another compilation. Pass token counts at runtime so compatible shapes can share a compiled kernel. With --no-fuse, the same attention schedule uses standard PyTorch operations.'],
      ['First call','Protecting different heads creates different attention shapes. Default dispatch can prepare each shape separately. OneShot skips cuDNN attention plans and uses FlashAttention on eligible inputs. This is separate from the Triton cache.']
    ],
    draw(i) {
      if (i===5) return text(200,27,'One input, many head layouts',ink,16,650) +
        all(3,j=>{const x=36+116*j; return text(x+47,55,[4,8,10][j]+' heads',grey,14)+
          all([4,8,10][j],a=>rect(x+9*a,67,7,27,blue,2,'none',wave(a)))+
          flow(`M${x+47} 102 Q${x+47} 124 ${200+65*(j-1)} 140`)+arrow(200+65*(j-1),140,90-25*(1-j));})+
        box(61,143,278,37,'FlashAttention on the GPU',ink,white) +
        text(200,211,'OneShot skips per-shape cuDNN plans',grey,14);
      if (i===4) return text(200,29,'Different sizes, same operation',ink,16,650) +
        all(3,j=>{
          const x=38+j*123;
          return all(j+3,a=>all(j+4,b=>rect(x+36+(b-(j+3)/2)*12,73+(a-(j+2)/2)*12,10,10,blue,1,'none',wave(a+b)))) +
            flow(`M${x+36} 108Q${x+36} 127 ${200+(j-1)*57} 144`) + arrow(200+(j-1)*57,144,90-25*(1-j));
        }) +
        box(62,146,276,38,'Cached normalization + rotation',ink,white) +
        text(200,216,'Reuse for compatible input shapes',grey,14);
      if (i===3) return text(200,29,'Special tokens take a shorter path',ink,16,650) +
        all(2,j=>all(6,k=>all(4,r=>rect(25+271*j+k*13,117+13*r,11,11,blue,1))) +
                   all(6,k=>dot(30+271*j+k*13,90,4.6,orange,wave(k+j)))) +
        flow('M103 90H146 M254 90H293',orange) + arrow(294,90,0,orange) +
        box(146,70,108,40,'Attention',clay,'#973f1d') +
        flow('M103 142H293') + arrow(294,142) + text(200,165,'Patches pass through',grey,13) +
        text(64,202,'Input') + text(334,202,'Output');
      if (i===2) return text(200,29,'Scale and add in one operation',ink,16,650) +
        box(20,61,100,41,'Old state',ash,ink) + box(20,127,100,41,'Update',sky) +
        box(20,183,100,33,'Scale',sky) +
        flow('M120 81H259Q269 81 269 91V111',grey) + arrow(269,112,90,grey) +
        rect(153,106,149,80,pale,12,blue) +
        flow('M120 148H176 M120 199H187Q197 199 197 189V169 M217 148H248 M289 148H354') +
        arrow(354,148) + dot(197,148,18,blue) + dot(269,148,18,blue) +
        text(197,155,'×',white,22) + text(269,155,'+',white,22) +
        text(361,133,'New',ink,14) + text(361,168,'state',ink,14);
      return text(200,29,i?'One combined kernel':'Separate kernels',ink,16,650) +
        rect(21,52,358,36,ash,4) + text(200,75,'GPU memory',grey) +
        (i ? rect(42,132,316,57,pale,8,blue) + flow('M168 160H230') + arrow(230,160)
           : flow('M146 138V89 M254 89V137',orange) + arrow(146,88,-90,orange) + arrow(254,138,90,orange) +
             text(200,116,'Transfer','#a84518',13)) +
        flow('M76 88V137 M324 138V89') + arrow(76,138,90) + arrow(324,88,-90) +
        box(50,140,120,41,'Normalize',blue,white) + box(230,140,120,41,'Rotate',blue,white) +
        text(200,217,i?'Keep the intermediate result on chip':'An intermediate write and read',grey);
    }
  };

  function passRibbon(count, active, y, orangeFinal = false) {
    const width = 368/count;
    return all(count,j => {
      const pass = j+1, x = 16 + width*j;
      const c = orangeFinal && pass===count ? orange : active.includes(pass) ? blue : ash;
      return rect(x+2,y,width-4,31,c,4) + text(x+width/2,y+21,pass,c===ash ? grey : white,15,650);
    });
  }

  figures.ensemble = {
    name:'Camera averaging and a single depth prediction',
    steps:[
      ['Collect','In this eight-pass example the camera head runs from pass 3. Each curve predicts the same camera path. The paths may use different axes, origins and scales.'],
      ['Align','Use the first camera to make the axes agree. Center each trajectory and scale it to a common radius. Average the camera predictions, correct the rotations and restore the final scale.'],
      ['Stable tail','Work backward from the final pass. Stop at the first large change in rotation, center or focal length. Here only passes 6–8 agree. If the last transition fails, use pass 8 alone.'],
      ['Depth once','Run the depth head only at the end. Combine each view’s final depth with the selected camera predictions. Changing the camera can still change a point’s position in 3D.']
    ],
    draw(i) {
      if (i===3) {
        return text(200,26,'Depth is decoded on pass 8 only',ink,16,650) +
          passRibbon(8,[6,7,8],43,true) +
          flow('M269 75V91H127V111') + arrow(127,111,90) +
          flow('M361 75V101H274V111',orange) + arrow(274,111,90,orange) +
          box(62,113,130,38,'Cameras 6–8') + box(211,113,130,38,'Depth 8',clay,'#953c18') +
          flow('M127 152V165H200V181 M276 152V165H200',grey) + arrow(200,184,90,grey) +
          box(134,185,132,36,'3D points',ink,white);
      }
      return text(200,26,['Raw camera tracks','Same axes and scale','Keep the stable suffix'][i],ink,16,650) +
        passRibbon(8,i===2?[6,7,8]:[3,4,5,6,7,8],43) +
        all(6,j=>{
          const points = Array.from({length:8},(_,k)=>{
            const u = (k-3.5)/3.5, r = i===0 ? .67+.07*j : 1;
            const bend = j<3 ? (3-j)*10 : .4*(6-j);
            return [200+138*u*r+(i===0?(j-2)*9:0),
              122+26*u*u + Math.cos(u*4)*bend + (i===0 ? 4*(j-2)+12*u*(2-j) : 0)];
          });
          const c = i===2 && j<3 ? line : j===5 ? ink : j<3 ? orange : blue;
          return path('M'+points.join('L'),c,j===5?2.5:1.4,wave(j)) +
            all(8,k=>dot(...points[k],j===5?3.3:2.2,c));
        }) + text(200,221,'Illustrative tracks · deviations exaggerated',grey,13);
    }
  };

  // Group 0 of hard/0 and hard/1. Upstream latent signals for passes 2…K,
  // rounded to four decimals. The blue prefix ends at the measured gate exit.
  const scan = [1.409,.811,.6013,.481,.3999,.3422,.3038,.2761,.2535,.2352,.2217,.2103,.1983];
  const old = [4.0783,2.9652,2.1733,1.848,1.7667,1.749,2.0932,3.0028,3.4979,3.0139,2.2723,
    1.7793,1.4733,1.4621,1.4427,1.4924,1.5598,1.5225,1.531,1.4939,1.7182,2.2192,3.133,
    3.4884,2.7543,2.0509,1.6785,1.4545,1.3998,1.4147,1.4894];

  figures.gate = {
    name:'Measured early-exit decisions on two 64-view inputs',
    steps:[
      ['Original rule','On this ScanNet++ v2 input, the change in latent features first fell below 0.2 on pass 14. The original model stopped there. Both this plot and the next use dense attention.'],
      ['Camera check','Passes 5–8 allow another exit. Here two consecutive camera changes were small and the latent change was at most 0.8, with no more than a 10% increase. Pass 5 qualified. Gray shows the original continuation.'],
      ['Last only','Keep the same test. Once it fires, use only the last camera estimate. The preceding estimates still inform the decision. On this input both choices trigger at pass 5 and decode depth once.'],
      ['Hard case','OldScandinavia’s latent change exceeded 0.8 throughout the extra exit window. The 0.2 cutoff never fired either. Both methods used all 32 passes on this input.']
    ],
    draw(i) {
      const hard = i===3, values = hard?old:scan, end = hard?32:(i?5:14);
      const x = k=>54+321*(k-2)/(values.length-1), y = v=>180-130*v/(hard?4.25:1.52);
      const points = values.map((v,k)=>[x(k+2),y(v)]);
      const scene = hard ? 'OldScandinavia' : 'ScanNet++ v2 · 725b8f0cba';
      return text(200,24,scene+' · 64 views',ink,15,650) +
        text(12,45,'Latent change',grey,13,500,'start') +
        (i ? rect(x(5)-4,52,x(8)-x(5)+8,128,sky,1) : '') +
        path('M54 51V180H375',line) +
        [0.2,0.8].map((v,k) => path(`M54 ${y(v)}H375`,k&&i ? blue : grey,1,'stroke-dasharray="3 4"') +
          text(44,y(v)+(hard?k?0:6:4),v.toFixed(1),grey,13,550,'end')).join('') +
        path('M'+points.join('L'),line,2.2) +
        path('M'+points.slice(0,end-1).join('L'),i?blue:ink,2.5) +
        all(values.length,j=>dot(...points[j],hard?1.9:2.9,j+2>end?line:i?blue:ink)) +
        dot(...points[end-2],5.5,orange,pulse) +
        [2,5,8,values.length+1].map(k=>text(x(k),199,k,grey,13)).join('') +
        text(200,225,['Original stop · pass 14','Stable mean · passes 3–5','Last prediction · pass 5','Both reach the cap · pass 32'][i],i?blue:ink,15,650);
    }
  };

  figures.stack = {
    name:'The combined schedule on a measured 64-view ScanNet++ v2 input',
    steps:[
      ['Full start','Begin with a dense pass to let every patch find matches across the scene. Fused kernels run throughout. Each column represents a pass, regardless of how many milliseconds it took.'],
      ['Sparse middle','Passes 2–5 use the head-aware pattern. Protected heads retain full attention. Other heads sample patch keys and correct their weights. The camera head starts on pass 3.'],
      ['Stop request','For this ScanNet++ sample the camera test fired on pass 5. A latent change below 0.2 can also request the finish. If neither rule fires, pass 32 is reserved for the finish.'],
      ['Full finish','Pass 6 restores full attention and decodes depth once. Here the last four camera predictions agreed. On other inputs, switching back to dense attention can leave only the final camera eligible.']
    ],
    draw(i) {
      const through = [1,4,5,6][i], x = j=>119+47*j;
      return text(200,26,'ScanNet++ v2 · 725b8f0cba · 64 views',ink,15,650) +
        text(16,57,'Pass',grey,13,600,'start') +
        all(6,j=>{
          const c = j===0 || j===5 ? ink : blue, on = j<through;
          return text(x(j),57,j+1,on?c:grey,14,650) +
            rect(x(j)-19,68,38,39,on?c:ash,3) +
            all(16,k=>{
              const full = j===0 || j===5 || k<4;
              return rect(x(j)-14+(k%4)*7.5,73+(k>>2)*7.5,5.5,5.5,!on ? line : full || k===5+j||k===12 ? white:'#638ff1',.5);
            });
        }) +
        ['Attention','Camera','Depth'].map((t,k)=>text(16,[93,137,172][k],t,grey,14,550,'start')).join('') +
        all(6,j=> j>=2 && j<through ? camera(x(j),141,0,blue,.93) : path(`M${x(j)-4} 132h8`,line)) +
        all(6,j=>j===5 && i===3 ? rect(x(j)-12,155,24,22,orange,2,'none',pulse) : path(`M${x(j)-4} 166h8`,line)) +
        (i===2 ? rect(x(4)-22,43,44,102,'none',5,orange,'stroke-width="2"') : '') +
        rect(16,190,359,32,pale,4) + text(195,211,['Full attention','Head-aware attention','Camera test passes','One dense finish'][i]+' · fused kernels',blue,14,600);
    }
  };

  figures.shortcuts = {
    name:'Fixed-point proposals in an illustrative two-dimensional state',
    steps:[
      ['Ordinary step','Suppose the network maps a hidden state to the next one. A fixed point is a state it leaves unchanged. Here two coordinates shrink at different rates in a toy map.'],
      ['Aitken','Estimate a step length from two recent changes. One multiplier stretches the whole update. It may help one coordinate more than another.'],
      ['Anderson','Mix recent network outputs to make their combined residual small. An ideal three-state fit can hit the fixed point of this simple linear map. The actual solver regularizes its fit.'],
      ['Broyden','Use the last step and its change in residual to update an estimate of how the map responds. The next proposal can turn away from the ordinary step.'],
      ['Latent mean','A plain mean of hidden states can pull us back toward older predictions. It also leaves no corresponding set of intermediate features for the depth head. The camera ensemble operates on decoded poses.']
    ],
    draw(i) {
      // F(x,y)=(.66x,.38y), starting at (1,1). Aitken and Broyden
      // use the first secant, and Anderson uses an ideal three-state fit.
      const a=[1,1], b=[.66,.38], c=[.66**2,.38**2];
      const sub=(u,v)=>u.map((x,k)=>x-v[k]);
      const plus=(u,t,v)=>u.map((x,k)=>x+t*v[k]);
      const inner=(u,v)=>u[0]*v[0]+u[1]*v[1];
      const r=sub(b,a), s=sub(c,b), d=sub(s,r);
      const jump=plus(b,Math.min(1.5,-inner(r,d)/inner(d,d)),s);
      const turn=plus(c,-inner(r,s)/inner(r,d),s);
      const mean=a.map((x,k)=>(x+b[k]+c[k])/3);
      const project=([x,y])=>[352-298*x,59+119*y];
      const pathPts=[a,b,c,[.66**3,.38**3],[.66**4,.38**4],[.66**5,.38**5],[0,0]].map(project);
      const p=project([c,jump,[0,0],turn,mean][i]);
      const from=pathPts[[1,1,2,1,2][i]];
      return text(200,25,'Toy state · two coordinates',ink,16,650) +
        path('M54 43V179H369',line) +
        path('M'+pathPts.join('L'),line,2.3) +
        all(6,j=>dot(...pathPts[j],j===0?5.5:3.8,j===0?ink:grey)) +
        text(54,199,'Start',grey,13) +
        text(365,47,'Fixed point',grey,13,550,'end') +
        dot(352,59,8,'none',`stroke="${teal}" stroke-width="2"`) +
        (i===4?all(3,j=>flow(`M${pathPts[j]}L${p}`,orange)):flow(`M${from}L${p}`,blue)) +
        dot(...p,5.8,i===4?orange:blue,pulse) +
        text(200,222,['Apply the same map again','Extend one step','Fit a mixture of three steps','Adjust direction using a secant','Average the first three states'][i],i===4?'#9e421a':blue,14,650);
    }
  };

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const countLabel = i => String(i).padStart(2,'0');

  function mount(root, figure) {
    const {steps, name, draw} = figure, n = steps.length;
    let index = 0, playing = !reduced.matches, visible = false, timer, motion;
    root.classList.add('flm-lab');
    root.setAttribute('role','group');
    root.setAttribute('aria-label',name);
    root.style.setProperty('--lf-n',n);
    root.style.setProperty('--lf-cols',n>4?3:2);
    root.innerHTML =
      '<div class="lf-stage"><div class="lf-frame"></div><div class="lf-list">' +
      all(n,i=>`<button class="lf-option" type="button"><span>${countLabel(i+1)}</span>${steps[i][0]}</button>`) +
      '</div></div>' +
      '<div class="lf-caption">' + all(n,i=>`<span>${steps[i][1]}</span>`) + '</div>' +
      '<div class="lf-controls"><button class="lf-play" type="button"></button>' +
      `<input type="range" aria-label="Diagram step" min="1" max="${n}" step="1" value="1">` +
      '<span class="lf-count"></span></div>';
    const $ = s=>root.querySelector(s);
    const play = $('.lf-play'), range = $('input');
    const buttons = root.querySelectorAll('.lf-option'), captions = root.querySelectorAll('.lf-caption span');

    function schedule() {
      window.clearTimeout(timer);
      window.clearInterval(motion);
      const running = visible && playing && !document.hidden;
      root.toggleAttribute('data-rest',!running);
      if (running) {
        const duration = Math.max(5000, 1850 + steps[index][1].split(/\s+/).length*230);
        if (figure.animate && !reduced.matches && (index===0 || index===5)) {
          const start = performance.now();
          motion = window.setInterval(()=>{
            const phase = (performance.now()-start)/duration*2*Math.PI;
            figure.animate(index,root,phase);
          }, 65);
        }
        timer = window.setTimeout(()=>show((index+1)%n),duration);
      }
      play.setAttribute('aria-label',playing?'Pause diagram':'Play diagram');
      play.title = play.getAttribute('aria-label');
      play.innerHTML = '<svg aria-hidden="true" viewBox="0 0 30 30" fill="currentColor">' +
        '<circle cx="15" cy="15" r="14"/>' +
        `<path fill="white" d="${playing?'M10 9h3.4v12H10z M16.6 9H20v12h-3.4z':'M11 8.5L22 15L11 21.5z'}"/></svg>`;
    }

    function show(next,manual = false) {
      if (manual) playing = false;
      index = next;
      buttons.forEach((b,i)=>{
        b.setAttribute('aria-pressed',String(i===index));
        captions[i].setAttribute('aria-hidden',String(i!==index));
      });
      $('.lf-caption').setAttribute('aria-live', manual?'polite':'off');
      range.value = String(index+1);
      range.setAttribute('aria-valuetext',steps[index][0]);
      $('.lf-count').textContent = countLabel(index+1)+' / '+countLabel(n);
      $('.lf-frame').innerHTML =
        `<svg role="img" aria-label="${steps[index][0]}" viewBox="0 0 400 240">` +
        `<g class="lf-enter">${draw(index)}</g></svg>`;
      schedule();
    }

    buttons.forEach((b,i)=>b.addEventListener('click',()=>show(i,true)));
    range.addEventListener('input',()=>show(Number(range.value)-1,true));
    play.addEventListener('click',()=>{playing=!playing; schedule();});
    document.addEventListener('visibilitychange',schedule);
    reduced.addEventListener('change',()=>{if (reduced.matches) playing=false; schedule();});
    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(([entry])=>{
        visible = entry.intersectionRatio>=.4;
        schedule();
      },{threshold:[0,.4]});
      observer.observe(root);
    } else visible=true;
    show(0);
  }

  document.querySelectorAll('[data-figure]').forEach(root=>{
    const figure = figures[root.dataset.figure];
    if (figure && !root.classList.contains('flm-lab')) mount(root,figure);
  });
})();
