//! Detail-only fixed-multiplier hard thresholding; the final lowpass is unchanged.
use crate::{Error, Gain, NoiseCalibration, Real, Result, ShearletPlan};
use crate::convolution::{ConvolutionShape,Convolver};
use crate::noise::{hash_tensor,mad_in_place};
use crate::pyramid::Domain;
use crate::scalar::cast;
use crate::shape::filled;
use ndarray::{Array3,ArrayView3,ArrayViewMutD,Ix3};

pub fn default_multipliers<T:Real>(levels:usize)->Vec<T> {(0..levels).map(|level|cast(if level==0 {3.3}else{3.0})).collect()}

/// Equality is discarded. Retained coefficients are not shrunk or otherwise changed.
pub fn hard_threshold_in_place<T:Real>(mut values:ArrayViewMutD<'_,T>,threshold:T)->Result<()> {
    if !threshold.is_finite() || threshold<T::zero() {return Err(Error::InvalidInput("threshold must be finite and nonnegative".into()));}
    for value in &mut values {if value.abs()<=threshold {*value=T::zero();}}
    Ok(())
}

pub fn validate_parameters<T:Real>(sigma:T,multipliers:&[T],levels:usize)->Result<()> {
    if !sigma.is_finite() || sigma<T::zero() {return Err(Error::InvalidInput("sigma must be finite and nonnegative".into()));}
    if multipliers.len()!=levels || multipliers.iter().any(|m|!m.is_finite() || *m<T::zero()) {return Err(Error::InvalidInput("multipliers must have one finite nonnegative value per level".into()));}
    Ok(())
}

impl<T:Real> ShearletPlan<T> {
    pub fn calibrate(&mut self,noise:ArrayView3<'_,T>)->Result<NoiseCalibration<T>> {
        self.validate_input(noise)?;self.preflight(false)?;
        let noise_hash=hash_tensor(noise.into_dyn());
        #[cfg(feature="cuda")]
        if let Some(cuda)=&mut self.cuda {
            let (lowpass_gain,values)=cuda.calibrate(noise)?;
            let mut values=values.into_iter();
            let mut gains=Vec::new();
            for (level,filters) in self.filters.levels.iter().enumerate() {for kernel in &filters.kernels {
                gains.push(Gain{cone:kernel.cone,level,l2:kernel.l2,l1:kernel.l1,value:values.next().ok_or_else(||Error::Backend("CUDA calibration returned too few gains".into()))?});
            }}
            if values.next().is_some() {return Err(Error::Backend("CUDA calibration returned too many gains".into()));}
            let calibration=NoiseCalibration{metadata:self.metadata.clone(),gains,lowpass_gain,noise_hash,origin:"supplied-unit-noise".into(),seed:None,stream:None};
            calibration.validate(&self.metadata)?;return Ok(calibration);
        }
        let (bands,mut approximation)=self.pyramid.as_ref().ok_or_else(||Error::Backend("CPU pyramid is unavailable".into()))?.decompose(noise.into_dyn(),Domain::Spatial)?.into_spatial()?;
        let lowpass_gain=mad_in_place(approximation.as_slice_mut().ok_or_else(||Error::Backend("calibration lowpass workspace is not contiguous".into()))?)?;
        let execution=self.convolution_execution(0)?;
        let mut gains=Vec::new();
        for (level,band) in bands.iter().enumerate() {
            let filters=&self.filters.levels[level];
            let mut prepared=Convolver::new(execution.clone())?.prepare(band.view(),&[filters.support;3],ConvolutionShape::Same)?;
            let mut coefficients=filled(band.shape(),T::zero(),"reused calibration coefficient workspace")?;
            for kernel in &filters.kernels {
                prepared.apply_into(kernel.data.view().into_dyn(),coefficients.view_mut())?;
                gains.push(Gain{cone:kernel.cone,level,l2:kernel.l2,l1:kernel.l1,value:mad_in_place(coefficients.as_slice_mut().ok_or_else(||Error::Backend("calibration coefficient workspace is not contiguous".into()))?)?});
            }
        }
        let calibration=NoiseCalibration{metadata:self.metadata.clone(),gains,lowpass_gain,noise_hash,origin:"supplied-unit-noise".into(),seed:None,stream:None};
        calibration.validate(&self.metadata)?;Ok(calibration)
    }

    pub fn denoise(&mut self,input:ArrayView3<'_,T>,sigma:T,multipliers:&[T],calibration:&NoiseCalibration<T>)->Result<Array3<T>> {
        self.validate_input(input)?;
        validate_parameters(sigma,multipliers,self.options.levels)?;
        // No FFT, calibration validation, or coefficient allocation for zero noise.
        if sigma==T::zero() {return Ok(input.to_owned());}
        calibration.validate(&self.metadata)?;self.preflight(false)?;
        #[cfg(feature="cuda")]
        if let Some(cuda)=&mut self.cuda {
            let mut gains=Vec::with_capacity(calibration.gains.len());
            for (level,filters) in self.filters.levels.iter().enumerate() {for kernel in &filters.kernels {gains.push(calibration.gain(kernel.cone,level,kernel.l2,kernel.l1)?);}}
            return cuda.denoise(input,sigma,multipliers,&gains);
        }
        let plan=self.pyramid.as_ref().ok_or_else(||Error::Backend("CPU pyramid is unavailable".into()))?;
        let mut pyramid=plan.decompose(input.into_dyn(),Domain::Spatial)?;
        let execution=self.convolution_execution(0)?;
        for (level,band) in pyramid.spatial_details_mut()?.iter_mut().enumerate() {
            let filters=&self.filters.levels[level];
            let mut prepared=Convolver::new(execution.clone())?.prepare(band.view(),&[filters.support;3],ConvolutionShape::Same)?;
            let mut sum=filled(band.shape(),T::zero(),"thresholded level sum")?;
            let mut cone_sum=filled(band.shape(),T::zero(),"reused thresholded cone sum")?;
            let mut coefficients=filled(band.shape(),T::zero(),"reused denoising coefficient workspace")?;
            for cone in 0..3 {
                cone_sum.fill(T::zero());
                for kernel in filters.kernels.iter().filter(|kernel|kernel.cone==cone) {
                    let threshold=multipliers[level]*sigma*calibration.gain(cone,level,kernel.l2,kernel.l1)?;
                    prepared.apply_into(kernel.data.view().into_dyn(),coefficients.view_mut())?;
                    hard_threshold_in_place(coefficients.view_mut(),threshold)?;
                    for (dst,&value) in cone_sum.iter_mut().zip(coefficients.iter()) {*dst=*dst+value;}
                }
                for (dst,&value) in sum.iter_mut().zip(cone_sum.iter()) {*dst=*dst+value;}
            }
            *band=sum;
        }
        Ok(plan.reconstruct(&pyramid)?.into_dimensionality::<Ix3>()?)
    }
}
