% SPDX-License-Identifier: MIT OR Apache-2.0
% Private numerical execution only. Upstream code is never redistributed here.
function export_reference(config_path)
  cfg = jsondecode(fileread(config_path));
  restoredefaultpath();
  addpath(fileparts(mfilename('fullpath')));
  % Explicit precedence resolves upstream's duplicate PolFreq/PolarToRec names.
  addpath(fullfile(cfg.stage, '3DBP'));
  addpath(fullfile(cfg.stage, 'CONVNFFT_Folder'));
  addpath(fullfile(cfg.stage, 'DenoiseDemo'));
  addpath(fullfile(cfg.stage, '3DShearTrans'));
  assert(isempty(which('inplaceprod')), 'Legacy inplaceprod must never be loadable');
  assert(strncmp(which('convnfft'), cfg.stage, length(cfg.stage)));
  global EXPORT_ROOT EXPORT_ENTRIES;
  EXPORT_ROOT = cfg.raw_output;
  EXPORT_ENTRIES = {};
  if ~exist(EXPORT_ROOT, 'dir'), mkdir(EXPORT_ROOT); end
  if isfield(cfg,'threads') && ~isempty(cfg.threads)
    fftw('threads',cfg.threads);
  end
  metadata = struct('interpreter', version(), 'interpreter_kind', 'GNU Octave', ...
                    'fftw_planner', fftw('planner'), 'fftw_threads', fftw('threads'), ...
                    'configuration', cfg);
  fftw_version = regexp(fftw('dwisdom'), 'fftw-[0-9][^\s()]*', 'match', 'once');
  if isempty(fftw_version)
    metadata.fftw_version = struct('state','unavailable','reason','FFTW wisdom lacks a version header');
  else
    metadata.fftw_version = fftw_version;
  end
  if strcmp(cfg.operation, 'fixtures')
    metadata.pyramid = export_pyramids();
    metadata.geometry = export_geometry();
    metadata.filters = export_filter_families();
  end
  metadata.shearlet = export_shearlet(cfg);
  metadata.arrays = EXPORT_ENTRIES;
  fid = fopen(fullfile(EXPORT_ROOT, 'manifest.json'), 'w');
  assert(fid >= 0, 'Cannot write reference manifest');
  unwind_protect
    fwrite(fid, jsonencode(metadata), 'char');
  unwind_protect_cleanup
    fclose(fid);
  end_unwind_protect
end

function put(group, key, data)
  global EXPORT_ROOT EXPORT_ENTRIES;
  assert(isnumeric(data) || islogical(data));
  file = [group '__' key '.mat'];
  save('-mat7-binary', fullfile(EXPORT_ROOT, file), 'data');
  EXPORT_ENTRIES{end+1} = struct('file', file, 'group', group, 'key', key, ...
    'shape', size(data), 'dtype', class(data), 'complex', ~isreal(data));
end

function out = export_pyramids()
  shape = [48 96 48];
  [r,c,f] = ndgrid(0:shape(1)-1, 0:shape(2)-1, 0:shape(3)-1);
  patterns = {2.5*ones(shape), zeros(shape), ...
    0.75 + sin(2*pi*(3*r/shape(1)+5*c/shape(2)+2*f/shape(3)))};
  patterns{2}(1,1,1) = 1;
  names = {'constant', 'impulse', 'sinusoid'};
  transitions = {@rcos, @(t) 0.5*rcos(t)};
  transition_names = {'default', 'scaled'};
  out = struct('shape', shape, 'levels', 3, 'modes', [1 1.5 2], ...
    'domains', {{'S','F'}}, 'transitions', {{'rcos', '0.5*rcos'}});
  for mode = [1 1.5 2]
    for domain = ['S' 'F']
      for t = 1:2
        theta = transitions{t};
        require_transition(theta);
        for p = 1:length(patterns)
          group = sprintf('pyramid_m%d_%s_%s_%s', round(10*mode), domain, ...
                          transition_names{t}, names{p});
          x = patterns{p};
          put(group, 'input', x);
          subs = PyrNDDec_mm(x, domain, 3, mode, theta);
          for level = 1:length(subs)
            put(group, sprintf('band_%d', level-1), subs{level});
          end
          put(group, 'reconstruction', PyrNDRec_mm(subs, domain, mode, theta));
        end
      end
    end
  end
  % The legacy routine lacks this boundary validation. Record that distinction;
  % do not alter its numerical source or falsely call it an upstream rejection.
  try
    require_transition(@(t) 0.1+0.9*rcos(t));
    error('The nonzero-cutoff validation unexpectedly accepted this transition');
  catch err
    out.nonzero_cutoff_rejected_by_export_contract = strcmp(err.identifier, 'reference:cutoff');
    out.nonzero_cutoff_message = err.message;
    if ~out.nonzero_cutoff_rejected_by_export_contract, rethrow(err); end
  end
end

function require_transition(theta)
  if theta(0) ~= 0
    error('reference:cutoff', 'A transition must vanish at the cutoff: theta(0)=0');
  end
  values = theta(linspace(0,1,1025));
  if any(~isfinite(values(:))) || any(values(:)<0) || any(values(:)>1)
    error('reference:transition', 'Transition samples must be finite and in [0,1]');
  end
end

function info = export_geometry()
  info = struct('supports', [8 24 25], 'coordinate_base', 0, ...
                'cone_order', 'source P2,P1,P3', 'radial_layout', 'i,k,j');
  order = [2 1 3];
  for n = info.supports
    [P,counts] = GeneratePyramidSection(n);
    for cone = 1:3
      group = sprintf('geometry_n%d_c%d', n, cone-1);
      src = order(cone);
      put(group, 'x', int64(P{src}.X)-1);
      put(group, 'y', int64(P{src}.Y)-1);
      put(group, 'z', int64(P{src}.Z)-1);
      put(group, 'multiplicity', counts{src});
    end
  end
end

function info = export_filter_families()
  families = {'weighted', 'inclusive', 'characteristic'};
  classes = {'double', 'single'};
  % Characteristic source fixes support at eight. A valid divisor schedule is
  % used rather than silently changing that source or inventing a 24-point oracle.
  info = struct('families', {families}, 'supports', [24 25 8], 'directions', [8 8], ...
                'characteristic_source_precision', 'double regardless of dataClass');
  d = cell(1,1); d{1} = {[8 8]};
  for k = 1:length(families)
    for precision = 1:length(classes)
      cls = classes{precision};
      if k == 1, F = GetMeyerBasedFilter(1,d,24,cls);
      elseif k == 2, F = GetMeyerBasedFilterNew(1,d,25,cls);
      else, F = GetCharacteristicBasedFilter(1,d,cls); end
      export_filters(F, sprintf('filter_%s_%s', families{k}, cls));
    end
  end
end

function export_filters(F, prefix)
  for cone = 1:3
    for level = 1:size(F,2)
      [n2,n1] = size(F{cone,level});
      for l1 = 1:n1
        for l2 = 1:n2
          group = sprintf('%s_c%d_l%d', prefix,cone-1,level-1);
          key = sprintf('kernel_%d_%d', l2-1,l1-1);
          kernel = F{cone,level}{l2,l1};
          put(group, key, kernel);
        end
      end
    end
  end
end

function metadata = export_shearlet(cfg)
  cls = cfg.data_class;
  levels = 3;
  directions = [8 6 4]; supports = [24 24 24]; multipliers = [3.3 3 3];
  dBand = cell(1,levels);
  dBand{levels} = {[8 8], [6 6], [4 4]};
  cold = tic();
  filter_start = tic();
  F = GetMeyerBasedFilter(levels,dBand,supports,cls);
  filter_seconds = toc(filter_start);
  if strcmp(cfg.operation, 'fixtures')
    export_filters(F, ['schedule_weighted_' cls]);
  end
  if isfield(cfg,'input_mat') && ~isempty(cfg.input_mat)
    loaded = load(cfg.input_mat, cfg.input_key);
    assert(isfield(loaded,cfg.input_key), 'Requested dataset key absent');
    clean = cast(loaded.(cfg.input_key),cls);
    assert(isequal(size(clean),reshape(cfg.shape,1,[])), 'Dataset shape mismatch');
  else
    shape = reshape(cfg.shape,1,[]);
    [r,c,f] = ndgrid(0:shape(1)-1,0:shape(2)-1,0:shape(3)-1);
    clean = cast(90+35*sin(2*pi*(r/shape(1)+2*c/shape(2))) ...
      +70*((r-shape(1)/2-0.18*shape(1)*sin(2*pi*f/shape(3))).^2 ...
      +(c-shape(2)/2).^2 < (0.18*min(shape(1:2)))^2),cls);
  end
  rng(cfg.seed,'twister');
  observation_state = rng();
  observation_noise = randn(size(clean),cls);
  observation = clean + cast(cfg.sigma,cls)*observation_noise;
  put('shared','clean',clean);
  put('shared','observation_noise',observation_noise);
  put('shared','observation',observation);
  rng(cfg.calibration_seed,'twister');
  calibration_state = rng();
  calibration_start = tic();
  if strcmp(cfg.protocol,'recalibrated')
    gains = NsstScalars(size(clean),F,cls);
    calibration_seconds = toc(calibration_start);
    % Replay exactly the pre-call RNG state, not just another seed label.
    post_calibration_state = rng();
    rng(calibration_state);
    calibration_noise = randn(size(clean),cls);
    replay_state = rng();
    assert(isequal(replay_state.State,post_calibration_state.State), ...
           'Recovered calibration tensor does not reproduce NsstScalars RNG consumption');
    rng(post_calibration_state);
    origin = 'shared-noise-recalibrated';
  elseif strcmp(cfg.protocol,'repository-cached')
    loaded = load(cfg.cache_path);
    assert(isfield(loaded,'nsstScalars'), 'Pinned cache lacks nsstScalars');
    gains = loaded.nsstScalars;
    calibration_seconds = toc(calibration_start);
    calibration_noise = randn(size(clean),cls);
    origin = 'committed-cache-unknown-historical-shape-filter-seed-provenance';
  else
    error('Unknown experiment protocol');
  end
  put('shared','calibration_noise',calibration_noise);
  put('shared','lowpass_gain',gains.lowPassEst);
  put('calibration','lowpass_gain',gains.lowPassEst);
  for cone = 1:3
    for level = 1:levels
      key = sprintf('gain_c%d_l%d',cone-1,level-1);
      put('shared',key,gains.bandEst{cone,level});
      put('calibration',key,gains.bandEst{cone,level});
      put('thresholds',sprintf('threshold_c%d_l%d',cone-1,level-1), ...
        multipliers(level)*cfg.sigma*gains.bandEst{cone,level});
    end
  end
  % Explicit corrected low-level chain retains BP{levels+1}, not BP{1}.
  [reconstruction,analysis_seconds] = run_chain(observation,F,gains,cfg.sigma, ...
    multipliers,cls,true);
  cold_seconds = toc(cold);
  put('result','denoised',reconstruction);
  if strcmp(cfg.operation,'fixtures')
    constant = cast(2.5*ones(size(clean)),cls);
    BP = DoPyrDec(constant,levels);
    broken = ShearTransform3D(constant,F);
    put('wrapper','constant',constant);
    put('wrapper','stored_approximation',broken.A);
    put('wrapper','correct_approximation',BP{levels+1});
    metadata.wrapper = struct('stored_shape',size(broken.A), ...
      'correct_shape',size(BP{levels+1}), ...
      'stored_max',max(abs(broken.A(:))), ...
      'correct_max',max(abs(BP{levels+1}(:))));
    try
      wrapper_rec = InvShearTransform3D(broken);
      put('wrapper','legacy_reconstruction',wrapper_rec);
      metadata.wrapper.inverse_error = '';
    catch err
      metadata.wrapper.inverse_error = err.message;
    end
    % Keep broken details but replace only the approximation to isolate defect.
    broken.A = BP{levels+1};
    corrected = InvShearTransform3D(broken);
    put('wrapper','corrected_reconstruction',corrected);
    metadata.wrapper.corrected_max_error = max(abs(corrected(:)-constant(:)));
    clear broken BP constant corrected;
  end
  warmup_start = tic();
  run_chain(observation,F,gains,cfg.sigma,multipliers,cls,false);
  warmup_seconds = toc(warmup_start);
  repeats = zeros(1,cfg.warm_repeats);
  for k = 1:cfg.warm_repeats
    start = tic();
    run_chain(observation,F,gains,cfg.sigma,multipliers,cls,false);
    repeats(k) = toc(start);
  end
  metadata.protocol = cfg.protocol;
  metadata.calibration_origin = origin;
  metadata.calibration_tensor_consumed_by_gain_estimator = strcmp(cfg.protocol,'recalibrated');
  metadata.directions = directions;
  metadata.supports = supports;
  metadata.multipliers = multipliers;
  metadata.mode = 1.5;
  metadata.boundary = 'zero extended linear directional convolution';
  metadata.directional_storage = 'one coefficient at a time; original source convolution, strict threshold, l1-outer/l2-inner cone sums';
  metadata.rng = 'Octave rng(seed,twister), actual exported tensors authoritative';
  metadata.observation_rng_state = observation_state;
  metadata.calibration_pre_call_rng_state = calibration_state;
  metadata.timing = struct('filter_seconds',filter_seconds, ...
    'calibration_seconds',calibration_seconds, ...
    'cold_compute_seconds',filter_seconds+calibration_seconds+analysis_seconds, ...
    'cold_compute_and_fixture_export_seconds',cold_seconds, ...
    'analysis_compute_seconds',analysis_seconds, ...
    'warmup_seconds',warmup_seconds, 'warm_compute_seconds',repeats, ...
    'warm_median_seconds',median(repeats), ...
    'warm_spread_seconds',max(repeats)-min(repeats), ...
    'synchronization','CPU calls are synchronous', ...
    'transfer_seconds',0,'io_included_in_cold_compute',false, ...
    'io_included_in_cold_compute_and_fixture_export',true);
end

function [out,compute_seconds] = run_chain(observation,F,gains,sigma,multipliers,cls,emit)
  levels = size(F,2);
  start = tic();
  BP = DoPyrDec(observation,levels);
  compute_seconds = toc(start);
  if emit
    for level=1:levels+1
      put('pyramid_observation',sprintf('band_%d',level-1),BP{level});
    end
    put('reference_coefficients','approximation',BP{levels+1});
  end
  synthesis = cell(1,levels+1);
  for level=1:levels, synthesis{level}=zeros(size(BP{level}),cls); end
  % Keep original ShDec coefficients and ShRec's l1-outer/l2-inner sum order,
  % but do not retain a cone's hundreds of full-volume arrays simultaneously.
  for cone=1:3
    for level=1:levels
      [n2,n1] = size(F{cone,level});
      partial = zeros(size(BP{level}));
      picks = unique([1 1; n2 n1; ceil(n2/2) ceil(n1/2)],'rows');
      for l1=1:n1
        for l2=1:n2
          start = tic();
          coefficient = cast(convnfft(BP{level},F{cone,level}{l2,l1},'same'),cls);
          compute_seconds = compute_seconds + toc(start);
          selected = emit && any(picks(:,1)==l2 & picks(:,2)==l1);
          key = sprintf('detail_c%d_l%d_l2_%d_l1_%d',cone-1,level-1,l2-1,l1-1);
          if selected, put('reference_coefficients',key,coefficient); end
          start = tic();
          coefficient(abs(coefficient) <= multipliers(level)*sigma*gains.bandEst{cone,level}(l2,l1)) = 0;
          partial = partial + coefficient;
          compute_seconds = compute_seconds + toc(start);
          if selected, put('thresholded_coefficients',key,coefficient); end
          clear coefficient;
        end
      end
      start = tic();
      synthesis{level} = synthesis{level} + partial;
      compute_seconds = compute_seconds + toc(start);
      clear partial;
    end
  end
  start = tic();
  synthesis{levels+1}=BP{levels+1};
  % The historical demo preserves the final lowpass without thresholding.
  out = DoPyrRec(synthesis);
  compute_seconds = compute_seconds + toc(start);
end

