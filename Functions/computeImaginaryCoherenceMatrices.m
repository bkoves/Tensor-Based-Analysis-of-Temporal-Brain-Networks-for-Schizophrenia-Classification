function imcohTensor = computeImaginaryCoherenceMatrices( ...
            data, windowSize, overlap, freqBand)
% COMPUTEIMAGINARYCOHERENCEMATRICES Computes band-limited imaginary coherence matrices.
%
% Inputs:
%   data       - EEG data of size [subjects x channels x samples].
%   windowSize - Window length in samples.
%   overlap    - Number of overlapping samples between consecutive windows.
%   freqBand   - Two-element frequency range [f_low f_high] in Hz. An empty
%                value uses the full positive-frequency range except DC and Nyquist.
%
% Output:
%   imcohTensor - Imaginary-coherence matrices of size
%                 [subjects x windows x channels x channels].

    fs = 1024;

    [numSubjects, numChannels, numSamples] = size(data);

    step = windowSize - overlap;
    numWindows = floor((numSamples - windowSize) / step) + 1;

    imcohTensor = zeros(numSubjects, numWindows, numChannels, numChannels);

    % windowing
    taper = hann(windowSize, 'periodic');
    taper = taper / sqrt(mean(taper.^2));  % energy normalization

    nfft = windowSize;
    freqs = (0:nfft-1) * fs / nfft;

    %% positive frequency indices (exclude DC, exclude Nyquist if even nfft)
    if mod(nfft,2) == 0
        posIdx = 2:(nfft/2);        % DC=1, Nyquist=nfft/2+1
    else
        posIdx = 2:((nfft+1)/2);    % DC=1
    end

    %% band selection
    if nargin < 4 || isempty(freqBand)
        % Full positive frequency range
        bandIdx = posIdx;
    else
        if numel(freqBand) ~= 2 || any(~isfinite(freqBand))
            error('freqBand must be [] or a finite 2-element vector [f_low f_high].');
        end
        f_low  = min(freqBand);
        f_high = max(freqBand);

        bandIdx = posIdx(freqs(posIdx) >= f_low & freqs(posIdx) <= f_high);

        if isempty(bandIdx)
            error('Selected frequency band does not overlap FFT bins.');
        end
    end

    % main loop
    for subj = 1:numSubjects
        for win = 1:numWindows

            startIdx = (win-1)*step + 1;
            endIdx   = startIdx + windowSize - 1;

            segment = squeeze(data(subj,:,startIdx:endIdx));  % [ch x win]
            segment = segment - mean(segment,2);              % demean
            segment = segment .* taper.';                     % taper

            X = fft(segment, nfft, 2);                        % [ch x nfft]
            Xb = X(:, bandIdx);                               % [ch x F]

            Sxx = abs(Xb).^2;                                 % [ch x F]

            for i = 1:numChannels
                Xi  = Xb(i,:);
                Sii = Sxx(i,:);

                for j = i:numChannels
                    Xj  = Xb(j,:);
                    Sjj = Sxx(j,:);

                    Sxy = Xi .* conj(Xj);
                    denom = sqrt(Sii .* Sjj);
                    denom(denom < eps) = NaN;

                    coherency = Sxy ./ denom;
                    imPart = imag(coherency);

                    val = mean(abs(imPart), 'omitnan');

                    imcohTensor(subj,win,i,j) = val;
                    imcohTensor(subj,win,j,i) = val;
                end
            end

            imcohTensor(subj,win,1:numChannels+1:end) = 0;
        end
    end
end
