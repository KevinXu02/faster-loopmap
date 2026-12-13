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

  // The feedback state and the retained decoder features leave the same
  // stack on separate paths. The first iteration skips the projection.
  function loop(stage) {
    const first = stage===0, feedback = stage===1, test = stage===2, stop = stage===3;
    const state = '#a5441f';
    const wire = (d,x,y,angle,on,color=blue) =>
      (on ? flow(d,color) : path(d,'#9ca8ba')) + arrow(x,y,angle,on ? color : '#9ca8ba');
    const panel = (x,y,w,h,on,tint=blue) =>
      rect(x,y,w,h,on ? tint===blue ? pale : '#fdf0e9' : white,6,
           on ? tint : line,`stroke-width="${on ? 1.7 : 1}"`);
    const active = first || feedback;
    const latent = feedback || test;
    return (
      panel(12,12,143,46,active) +
      text(83.5,31,'Input features x₀',active ? blue : ink,15,650) +
      text(83.5,48,'Built once',grey,14) +
      wire('M156 40H214',219,40,0,first) +
      text(187,31,'k = 1',first ? blue : grey,13.5,600) +
      wire('M84 59V78',84,82,90,feedback) +

      panel(12,83,143,36,feedback,state) +
      text(83.5,106,'Mix x₀ and zₖ',feedback ? state : ink,16,650) +
      wire('M156 100H214',219,100,0,feedback,state) +
      text(187,90,'k + 1',feedback ? state : grey,13.5,600) +

      rect(220,12,168,101,active ? ink : ash,6) +
      text(304,33,'24 pairs of layers',active ? white : ink,16,650) +
      text(304,51,'In and across photos',active ? sky : grey,13.5) +
      all(24,j=>rect(233+6*j,61,4,9,active ? '#8bb1ff' : '#9eacc0',1) +
                rect(233+6*j,73,4,9,active ? '#f3b385' : '#9eacc0',1)) +
      (first ? '<g data-sweep>'+rect(233,61,4,21,white,1)+'</g>' : '') +
      text(304,102,'Reused each iteration',active ? white : grey,13.5) +

      // The final cross-view stream feeds both the next input and the test.
      (latent ? flow('M240 113V136Q240 145 231 145H184',state) :
        path('M240 113V136Q240 145 231 145H184','#9ca8ba')) +
      wire('M184 145H93Q84 145 84 136V124',84,120,-90,feedback,state) +
      text(162,138,'Updated state zₖ',latent ? state : grey,13.5,600) +
      text(303,139,'Saved',stop ? blue : grey,14,600) +
      text(303,156,'features',stop ? blue : grey,14,600) +
      wire('M184 145V158',184,162,90,test,state) +
      dot(184,145,3,latent ? state : grey) +

      panel(12,163,193,66,test || stop,state) +
      text(108.5,181,'Change in camera slots',ink,14) +
      text(108.5,198,'+ change in tiles',ink,14) +
      text(108.5,219,'Sum &lt; 0.2   or   k = 32',test || stop ? state : ink,15,650) +
      wire('M206 207H254',259,207,0,stop,state) +
      text(232,198,'Stop',stop ? state : grey,13.5,600) +

      wire('M368 113V174',368,178,90,stop) +
      panel(260,179,128,50,stop) +
      text(324,199,'Read out once',stop ? blue : ink,15,650) +
      text(324,218,'Cameras + depth',grey,13.5)
    );
  }

  const figures = {
    loop: {
      name:'How LoopMap refines its estimates with each iteration',
      draw:loop,
      animate(i,root,t) {
        const pair = Math.floor(24*(3*t/(2*Math.PI)%1));
        root.querySelector('[data-sweep]').setAttribute('transform',`translate(${pair*6} 0)`);
      },
      steps:[
        ['First iteration','LoopMap turns each small image tile (a patch) into a list of numbers (a token). It builds the input x₀ once. In the first iteration (k = 1), each of 24 pairs of layers looks for matches within a photo, then across photos.'],
        ['Next iteration','The letter k counts iterations. After iteration k, the last layer to compare photos returns its working memory, zₖ. The model mixes those numbers with the original x₀ and runs the same 24 pairs of layers again.'],
        ['Check progress','Starting with iteration 2, measure how much the numbers in each token changed (root mean square error, RMSE). Add the averages for camera tokens, which describe viewpoints, and patch tokens. Skip the spare memory slots (registers).'],
        ['Read the result','When the total change falls below 0.2 or k reaches 32, the loop stops. LoopMap uses the features saved in the final iteration to estimate where each camera was, which way it faced and the depth at each pixel.']
      ]
    }
  };

  // The tiny grids model selection. Only the labelled probe statistics below
  // come from actual inputs. An attention logit is a score before softmax.
  figures.head = {
    name:'Which searches need every image tile?',
    steps:[
      ['Find a match','Suppose the tile on the left shows a window. Which tiles on the right show the same window? Each of 16 heads compares the tiles in its own way. A closer match gets more weight.'],
      ['Keep all tiles','A focused head might rely on a single window corner. We group tiles into sets of 128. If the top fifth of sets get over 65% of the weight on tiles in our test room, that head gets to see every tile.'],
      ['Take a sample','In other heads, each tile checks about 1 in 8 tiles per photo plus all 17 orange dots. One dot holds camera information and 16 serve as working memory (registers). Whenever an orange dot needs an update, it can still look at every tile.'],
      ['Fix the weights','Suppose all scores are equal. Keeping 8 of 64 tiles drops their share from 79% to 32%. Give each sampled tile eight votes to restore 79%. The 17 orange dots still get one vote each.'],
      ['New scenes','We repeated the focus test on 83 scenes at each photo count. Blue shows how many of the original 55 heads still qualified on average. Orange counts extra heads that qualified outside the list.']
    ],
    draw(i) {
      if (i===4) return text(200,26,'How many heads meet the threshold?',ink,16,650) +
        text(26,54,'Photos',grey,13,600,'start') + text(127,54,'Kept from 55',blue,13,600) +
        text(336,54,'Outside list',orange,13,600) +
        all(MEASURED.overlap.length,j=>{
          const [n,hit,miss]=MEASURED.overlap[j], y=83+42*j;
          return text(42,y,n,ink,15,600) + bar(82,y-11,151,hit/55,blue,12) +
            text(265,y,hit.toFixed(1),blue,15,600) + text(336,y,'+'+miss.toFixed(1),'#ad461c',15,600);
        });
      if (i===3) return text(200,27,'How much weight goes to image tiles?',ink,16,650) +
        all(3,j=>{
          const n = [64,8,64][j], y = 55+j*50;
          return text(20,y,['All 64 tiles','8 sampled tiles','8 tiles with 8 votes each'][j],ink,14,550,'start') +
            text(380,y,Math.round(100*n/(n+17))+'%',blue,16,650,'end') +
            rect(20,y+10,360,12,orange,2) + rect(20,y+10,360*n/(n+17),12,blue,2,'none','class="lf-load"');
        }) + dot(68,215,5,blue) + text(81,220,'Image tiles',ink,14,550,'start') +
        dot(193,215,5,orange) + text(206,220,'17 other slots',ink,14,550,'start');
      const chosen = [5,2,4,0,6,1,3,5];
      return text(200,28,['Looking for a match in one photo','Focused search · keep every tile','Broad search · sample 1 in 8 tiles'][i],ink,16,650) +
        all(8,j=>{
          const k = i===1 ? [1,2,1,2,3,1,4,1][j] : chosen[j];
          return path(`M57 122L${115+18*k} ${57+18*j}`,i===1&&j<4?orange:blue,i===1&&j<4?2.3:.85,wave(j));
        }) +
        dot(56,122,14,ink) + text(56,127,'?',white,15,650) +
        text(55,158,'Window tile',grey,13) +
        all(64,j=>{
          const r = j>>3, k = j%8;
          const hot = i===1 && (r<4 && k>0 && k<4);
          const active = i!==2 || chosen[r]===k;
          return rect(107+18*k,49+18*r,16,16,hot ? '#1547b4' : active ? (i===2?blue:'#93b8fb') : ash,2,'none', active ? wave(j) : '');
        }) +
        all(17,j=>dot(109+8.5*j,205,3.1,orange)) +
        text(319,99,i===2?'8 / 64':'64 / 64',blue,21,650) + text(319,120,'tiles searched',grey,14) +
        text(319,161,'17 / 17','#ae461c',21,650) + text(319,182,'camera + memory',grey,14);
    }
  };

  figures.selection = {
    name:'How to pick fewer photos or group similar image tiles',
    steps:[
      ['One shared set','Similar photos sit close together here. Pick 25 blue dots spread across the diagram. Use that set for every search. Bars show the attention each selection captures on average across 83 scenes of 96 photos each.'],
      ['Similar photos','The orange ring marks the photo looking for matches. “Nearest” keeps it and its 24 most similar photos. “Shared + self” swaps it into the shared 25 if missing. All three methods get 25 photos.'],
      ['Group tiles','Imagine four tiles showing the same blank wall. We can search once for the group and send the same update back to all four tiles. Each keeps its own starting description.'],
      ['All 83 scenes','Each bar compares two sets of 25 photos for one scene. A gain of 10 means the nearest photos received 10 percentage points more of the model’s attention. The shared set won in just one scene.']
    ],
    draw(i) {
      if (i===2) {
        const colors = [blue,orange,teal];
        return text(200,28,'Twelve tiles can share three searches',ink,16,650) +
          all(12,j=>{
            const group = [0,1,0,0,2,1,1,2,0,1,2,2][j], y=53+j*12, y2=65+51*group;
            return path(`M72 ${y}C130 ${y} 131 ${y2} 172 ${y2} M228 ${y2}C269 ${y2} 270 ${y} 328 ${y}`,colors[group],1.25,wave(j)) +
              rect(53,y-4,19,8,colors[group]) + rect(328,y-4,19,8,colors[group]);
          }) + all(3,k=>rect(172,48+k*51,56,34,colors[k],4)+text(200,70+k*51,'× 4',white)) +
          text(61,222,'12 tiles') + text(200,222,'3 groups') + text(339,222,'12 updates');
      }
      if (i===3) {
        const gains = MEASURED.gains;
        const y = g=>176-6*g;
        return text(200,27,'Which photos got more attention?',ink,16,650) +
          [0,10,20].map(g=>path('M55 '+y(g)+'H380',line,1) +
            text(47,y(g)+4,(g?'+':'')+g,grey,12,500,'end')).join('') +
          all(gains.length,j=>{
            const g=gains[j];
            return rect(56+3.89*j,Math.min(y(g),y(0)),3.2,Math.max(.9,6*Math.abs(g)),g>0?blue:orange,.8);
          }) +
          text(210,205,'83 scenes, smallest gain first',ink,14,600) +
          text(210,225,'Nearest minus shared, in percentage points',grey,13);
      }
      // The view layout is schematic. The bars use all matched 96-view inputs.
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
      return text(200,28,'Choosing 25 photos out of 96',ink,16,650) +
        all(25,j=>path(`M${qx} ${qy}L${pts[chosen[j]]}`,'#98b3ef',.8,wave(j))) +
        all(96,j=>dot(...pts[j],chosen.includes(j)?4.6:3.25,chosen.includes(j)?blue:line)) +
        dot(qx,qy,8,'none',`stroke="${orange}" stroke-width="2"`) +
        text(108,211,'Similar photos sit closer',grey,13) +
        all(3,j=>{
          const value=MEASURED.coverage[j], y=62+51*j, on=j===(i?2:0);
          const c=on?blue:grey;
          return text(213,y,['Shared','Shared + self','Nearest'][j],ink,13,600,'start') +
            text(385,y,value.toFixed(2)+'%',c,15,650,'end') +
            bar(213,y+9,172,value/100,c,10);
        }) + text(300,211,'Average share of attention',grey,13);
    }
  };

  figures.hybrid = {
    name:'How the hybrid method chooses which tiles to compare',
    steps:[
      ['Group tiles','Early layers keep every tile in the photo looking for matches. Green dots summarize similar tiles from each photo, including that one. Larger groups have more influence. Orange camera and memory slots stay separate.'],
      ['Shift the grid','Keep every tile in the first photo. In the others, keep a 3 × 3 square in each 4 × 4 region before layer 18, then in each 5 × 5 region. Shift the square between photos so different details survive.'],
      ['Keep detail','The four blue marks show where we keep every tile to protect fine matches. These are layers 12, 13, 15 and 16, counting from zero. The five orange layers only exchange camera and memory information.'],
      ['Final check','Once the model is ready to stop, give it one more iteration. All 19 layers that compare image tiles across photos can check every tile again. This last iteration counts toward the limit.']
    ],
    draw(i) {
      const titles = ['Keep the detail in one photo','Shift the sample across photos','Protect four layers from sampling','Final iteration · check every tile'];
      return text(200,25,titles[i],ink,16,650) +
        all(3,f=>{
          const x=20+125*f, exact = i>=2 || (i===0 ? f===1 : f===0);
          return text(x+54,51,['First photo','This photo','Other photo'][f],grey,14) +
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
        text(200,226,['Green dots group similar image tiles','Keep 3 × 3 tiles out of each 5 × 5 region',
                      'Four full searches · five skip image tiles','All 19 layers can search every tile'][i],grey,14);
    }
  };

  figures.fusion = {
    name:'How combining GPU programs saves trips to memory',
    steps:[
      ['Two programs','A small program on the GPU is called a kernel. Here the first puts search requests and candidate descriptions on a common scale. The second reads those numbers back from GPU memory to add position information.'],
      ['Join the steps','One program does both jobs. It rescales the numbers, then rotates pairs of them as needed to record where each tile sits. It uses 32-bit arithmetic (FP32) and stores the results in 16 bits (BF16).'],
      ['Scale and add','A layer suggests an update to the current numbers. One GPU program multiplies the update by a scale and adds it to the old numbers. Small rounding differences can grow with each iteration.'],
      ['Skip a copy','Five layers compare only camera and memory slots across photos. We send the orange dots directly to those layers. The blue image tiles stay in place, so we avoid copying the whole grid.'],
      ['Reuse code','Preparing GPU code takes time. We tell the program the input size when it runs, so it can handle several image sizes without rebuilding. The --no-fuse option runs separate PyTorch operations.'],
      ['First run','Each blue bar is a head, one independent search for matches. Different group sizes can make the GPU library cuDNN plan each search separately. We skip this setup and use FlashAttention when available.']
    ],
    draw(i) {
      if (i===5) return text(200,27,'One scene, several search sizes',ink,16,650) +
        all(3,j=>{const x=36+116*j; return text(x+47,55,[4,8,10][j]+' heads',grey,14)+
          all([4,8,10][j],a=>rect(x+9*a,67,7,27,blue,2,'none',wave(a)))+
          flow(`M${x+47} 102 Q${x+47} 124 ${200+65*(j-1)} 140`)+arrow(200+65*(j-1),140,90-25*(1-j));})+
        box(61,143,278,37,'FlashAttention on the GPU',ink,white) +
        text(200,211,'We skip planning for each size',grey,14);
      if (i===4) return text(200,29,'Different sizes, same operation',ink,16,650) +
        all(3,j=>{
          const x=38+j*123;
          return all(j+3,a=>all(j+4,b=>rect(x+36+(b-(j+3)/2)*12,73+(a-(j+2)/2)*12,10,10,blue,1,'none',wave(a+b)))) +
            flow(`M${x+36} 108Q${x+36} 127 ${200+(j-1)*57} 144`) + arrow(200+(j-1)*57,144,90-25*(1-j));
        }) +
        box(62,146,276,38,'One program to scale and rotate',ink,white) +
        text(200,216,'Reuse the program for different sizes',grey,14);
      if (i===3) return text(200,29,'Only the orange dots need work',ink,16,650) +
        all(2,j=>all(6,k=>all(4,r=>rect(25+271*j+k*13,117+13*r,11,11,blue,1))) +
                   all(6,k=>dot(30+271*j+k*13,90,4.6,orange,wave(k+j)))) +
        flow('M103 90H146 M254 90H293',orange) + arrow(294,90,0,orange) +
        box(146,70,108,40,'Attention',clay,'#973f1d') +
        flow('M103 142H293') + arrow(294,142) + text(200,165,'Tiles stay unchanged',grey,13) +
        text(64,202,'Input') + text(334,202,'Output');
      if (i===2) return text(200,29,'Scale and add in one operation',ink,16,650) +
        box(20,61,100,41,'Old numbers',ash,ink) + box(20,127,100,41,'Update',sky) +
        box(20,183,100,33,'Scale',sky) +
        flow('M120 81H259Q269 81 269 91V111',grey) + arrow(269,112,90,grey) +
        rect(153,106,149,80,pale,12,blue) +
        flow('M120 148H176 M120 199H187Q197 199 197 189V169 M217 148H248 M289 148H354') +
        arrow(354,148) + dot(197,148,18,blue) + dot(269,148,18,blue) +
        text(197,155,'×',white,22) + text(269,155,'+',white,22) +
        text(361,133,'New',ink,14) + text(361,168,'values',ink,14);
      return text(200,29,i?'One combined GPU program':'Two separate GPU programs',ink,16,650) +
        rect(21,52,358,36,ash,4) + text(200,75,'GPU memory',grey) +
        (i ? rect(42,132,316,57,pale,8,blue) + flow('M168 160H230') + arrow(230,160)
           : flow('M146 138V89 M254 89V137',orange) + arrow(146,88,-90,orange) + arrow(254,138,90,orange) +
             text(200,116,'Copy','#a84518',13)) +
        flow('M76 88V137 M324 138V89') + arrow(76,138,90) + arrow(324,88,-90) +
        box(50,140,120,41,'Rescale',blue,white) + box(230,140,120,41,'Add position',blue,white) +
        text(200,217,i?'Send the numbers directly to the next step':'Write to memory, then read it back',grey);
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
      ['Track cameras','Each curve shows one guess at the camera path, with a dot for each photo. The camera head is the part of LoopMap that makes these guesses. Here we run it in iterations 3 through 8.'],
      ['Line them up','Two paths can describe the same walk at different sizes and angles. Use the first camera to align directions. Center the paths and match their sizes. Average the cameras, then restore the scale of the final path.'],
      ['Check agreement','Start at iteration 8 and walk backward until camera position, direction or zoom changes too much. Here iterations 6–8 agree. If 7 and 8 disagree, use 8 alone.'],
      ['Depth once','Only iteration 8 estimates depth at every pixel. The camera tells us which way to look, and depth tells us how far into the scene to go. Changing the camera can move a 3D point even when depth stays the same.']
    ],
    draw(i) {
      if (i===3) {
        return text(200,26,'Estimate depth only in iteration 8',ink,16,650) +
          passRibbon(8,[6,7,8],43,true) +
          flow('M269 75V91H127V111') + arrow(127,111,90) +
          flow('M361 75V101H274V111',orange) + arrow(274,111,90,orange) +
          box(62,113,130,38,'Cameras · 6–8') + box(211,113,130,38,'Depth · 8',clay,'#953c18') +
          flow('M127 152V165H200V181 M276 152V165H200',grey) + arrow(200,184,90,grey) +
          box(134,185,132,36,'3D points',ink,white);
      }
      return text(200,26,['One path estimate per iteration','Paths lined up at the same scale','Keep the last paths that agree'][i],ink,16,650) +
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
        }) + text(200,221,'Example paths · differences enlarged',grey,13);
    }
  };

  // Same scene order on each tab. Each dataset is sorted by the original K,
  // with the camera gate as the tie-breaker. The third tab isolates averaging.
  figures.gate = {
    name:'Stopping rules on 35 scenes with 64 views each',
    steps:[
      ['LoopMap','Each bar tracks one of 35 scenes, with 64 photos per scene. Its height shows how many iterations LoopMap ran (K). Bars that reach 32 used the full budget. Follow the same bars across the next steps.'],
      ['Camera check','In iterations 5–8 we can also stop if the cameras barely move twice in a row and the internal numbers change little enough. Gray shows iterations saved. Here we use only the last camera estimate.'],
      ['Average','Stop at the same iteration and average the final camera estimates that agree. AUC@5 rewards camera pairs with small angular errors, measured up to 5°. Blue shows gains over the last estimate alone. Orange shows losses.'],
      ['Ours','We search fewer tiles in the middle iterations and check all tiles again at the end. Gray shows iterations saved compared with LoopMap. Orange shows extra iterations. Two bars of equal height can still take different times.']
    ],
    draw(i) {
      const rows = MEASURED.gates, changes = i===2;
      const y = k=>changes ? 149-165*k : 186-4.15*k;
      const ticks = changes ? [-.2,0,.2,.4,.6] : [0,8,16,24,32];
      const first=44, dx=9.55;
      const x = j=>first+j*dx+(j>=30?6:0);
      const metric = changes?'Camera score change (AUC@5 points)':'Iterations per scene';
      return text(200,25,metric,ink,16,650) +
        ticks.map(k=>path('M40 '+y(k)+'H386',k===0?grey:line,1) +
          text(33,y(k)+4,(k>0&&changes?'+':'')+k,grey,12,550,'end')).join('') +
        all(rows.length,j=>{
          const r=rows[j], v=r[i], baseline=r[0], left=x(j);
          if (changes) return rect(left,Math.min(y(v),y(0)),7,Math.max(1,165*Math.abs(v)),v>0?blue:v<0?orange:grey,1);
          return rect(left,y(baseline),7,y(0)-y(baseline),line,1) +
            rect(left,y(v),7,y(0)-y(v),i?blue:ink,1) +
            (v>baseline?rect(left,y(v),7,y(baseline)-y(v),orange,1):'');
        }) +
        path('M333 44V192',line,1,'stroke-dasharray="2 3"') +
        text(184,217,'ScanNet++',ink,14,600) + text(357,217,'TartanAir',ink,13,600);
    }
  };

  figures.stack = {
    name:'An example of finishing after six iterations',
    steps:[
      ['Full search','Each column shows one iteration. White squares show the tiles available for matching. Start with all tiles so the model can find the same window in distant photos. We combine GPU operations in every iteration.'],
      ['Sample tiles','In iterations 2–5, heads that rely on a few precise matches still search every tile. The others search a sample and give each sampled tile extra weight. We start estimating cameras in iteration 3.'],
      ['Request a stop','Here the cameras settle by iteration 5. A change below 0.2 in the model’s internal numbers can also trigger the final iteration. If neither test succeeds, we reserve iteration 32 for that final check.'],
      ['Final check','In iteration 6 every tile can look for matches everywhere again. Estimate depth just once. Average the final camera estimates that agree. If the cameras jump in the last iteration, use only the newest estimate.']
    ],
    draw(i) {
      const through = [1,4,5,6][i], x = j=>119+47*j;
      return text(200,26,'How an early exit works',ink,15,650) +
        text(16,57,'Iteration',grey,13,600,'start') +
        all(6,j=>{
          const c = j===0 || j===5 ? ink : blue, on = j<through;
          return text(x(j),57,j+1,on?c:grey,14,650) +
            rect(x(j)-19,68,38,39,on?c:ash,3) +
            all(16,k=>{
              const full = j===0 || j===5 || k<4;
              return rect(x(j)-14+(k%4)*7.5,73+(k>>2)*7.5,5.5,5.5,!on ? line : full || k===5+j||k===12 ? white:'#638ff1',.5);
            });
        }) +
        ['Tile search','Camera','Depth'].map((t,k)=>text(16,[93,137,172][k],t,grey,14,550,'start')).join('') +
        all(6,j=> j>=2 && j<through ? camera(x(j),141,0,blue,.93) : path(`M${x(j)-4} 132h8`,line)) +
        all(6,j=>j===5 && i===3 ? rect(x(j)-12,155,24,22,orange,2,'none',pulse) : path(`M${x(j)-4} 166h8`,line)) +
        (i===2 ? rect(x(4)-22,43,44,102,'none',5,orange,'stroke-width="2"') : '') +
        rect(16,190,359,32,pale,4) + text(195,211,['All tiles','Sample some tiles','Cameras settle','Check all tiles'][i]+' · combined GPU steps',blue,14,600);
    }
  };

  figures.shortcuts = {
    name:'Four ways to change the path to a fixed point',
    steps:[
      ['Usual step','Imagine two numbers hold everything the model knows. They set the position of a dot. Each iteration shrinks them at different rates. At the green ring the next iteration leaves the dot still. That is a fixed point.'],
      ['Aitken','Watch how the last two moves changed in size and direction. Aitken uses them to estimate how much farther to go along the latest direction. A longer step may help one coordinate more than the other.'],
      ['Anderson','Anderson mixes recent results to find a point that would barely move in the next iteration. Three results are enough to reach the ring in this simple example. A real model can miss.'],
      ['Broyden','Broyden watches how the model’s suggested move changes after one step. It uses that change to work backward from the goal and predict a better next move.'],
      ['Average states','The orange dot averages the first three positions and falls behind the latest one. Here each position stands for the model’s internal numbers, or latent state. Our camera average uses the predicted cameras.']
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
      return text(200,25,'Two numbers set the dot’s position',ink,16,650) +
        path('M54 43V179H369',line) +
        path('M'+pathPts.join('L'),line,2.3) +
        all(6,j=>dot(...pathPts[j],j===0?5.5:3.8,j===0?ink:grey)) +
        text(54,199,'Start',grey,13) +
        text(365,47,'Fixed point',grey,13,550,'end') +
        dot(352,59,8,'none',`stroke="${teal}" stroke-width="2"`) +
        (i===4?all(3,j=>flow(`M${pathPts[j]}L${p}`,orange)):flow(`M${from}L${p}`,blue)) +
        dot(...p,5.8,i===4?orange:blue,pulse) +
        text(200,222,['Run one more iteration','Take a longer step','Combine three recent results','Learn from the previous step','Average the first three positions'][i],i===4?'#9e421a':blue,14,650);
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
