function varargout = kvlGetCroppedRegion( varargin )
%
%

numberOfOutputs = 4;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'GetCroppedRegion', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
